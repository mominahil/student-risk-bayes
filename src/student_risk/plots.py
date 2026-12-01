"""Figures for the audit. Colours follow a fixed categorical order (blue, then
orange); text uses ink tokens rather than series colours; grids are recessive.
Every chart with two or more series carries a legend."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402

from .data import STATES  # noqa: E402

SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]  # blue, orange, aqua, yellow


def _style(ax, grid_axis="y"):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.xaxis.label.set_color(INK2)
    ax.yaxis.label.set_color(INK2)
    ax.title.set_color(INK)


def _legend(ax, **kw):
    leg = ax.legend(frameon=False, fontsize=9, **kw)
    for text in leg.get_texts():
        text.set_color(INK2)
    return leg


def _save(fig, path):
    fig.patch.set_facecolor(SURFACE)
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor=SURFACE)
    plt.close(fig)


def plot_roc(y, oof: dict[str, np.ndarray], path):
    """Out-of-fold ROC curves, one line per model (at most four)."""
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    _style(ax, "both")
    ax.plot([0, 1], [0, 1], color=AXIS, linewidth=1, linestyle=(0, (4, 3)))
    for color, (name, p) in zip(SERIES, oof.items()):
        fpr, tpr, _ = roc_curve(y, p)
        ax.plot(fpr, tpr, color=color, linewidth=2, label=f"{name} (AUC {roc_auc_score(y, p):.2f})")
    ax.set_xlabel("False-positive rate")
    ax.set_ylabel("True-positive rate")
    ax.set_title("Out-of-fold ROC", loc="left", fontsize=11)
    _legend(ax, loc="lower right")
    _save(fig, path)


def plot_group_rates(group_df, model: str, path):
    """True- and false-positive rate per group, one panel per protected attribute.
    ``group_df`` needs columns attribute, group, n, tpr, fpr."""
    attrs = list(dict.fromkeys(group_df["attribute"]))
    fig, axes = plt.subplots(1, len(attrs), figsize=(3.6 * len(attrs), 3.8), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, attr in zip(axes, attrs):
        _style(ax)
        sub = group_df[group_df["attribute"] == attr].copy()
        sub["rank"] = sub["group"].map({s: i for i, s in enumerate(STATES[attr])})
        sub = sub.sort_values("rank")
        x = np.arange(len(sub))
        w = 0.38
        ax.bar(x - w / 2, sub["tpr"], w, color=SERIES[0], edgecolor=SURFACE, linewidth=2, label="Caught (TPR)")
        ax.bar(x + w / 2, sub["fpr"], w, color=SERIES[1], edgecolor=SURFACE, linewidth=2, label="Wrongly flagged (FPR)")
        ax.set_xticks(x, [f"{g}\nn={n}" for g, n in zip(sub["group"], sub["n"])])
        ax.set_title(attr, loc="left", fontsize=10)
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("Rate")
    handles, names = axes[0].get_legend_handles_labels()
    leg = fig.legend(handles, names, loc="upper right", ncol=2, frameon=False, fontsize=9)
    for text in leg.get_texts():
        text.set_color(INK2)
    fig.suptitle(f"{model}: error rates by group", x=0.01, ha="left", fontsize=11, color=INK)
    _save(fig, path)


def plot_sampling(summary, path, small: int | None = None, large: int | None = None):
    """Sampling error against sample budget, and sampling efficiency against the
    amount of evidence. ``summary``: method, evidence_size, n_samples,
    mean_abs_error, mean_efficiency."""
    sizes = sorted(summary["evidence_size"].unique())
    small = sizes[0] if small is None else small
    large = sizes[-1] if large is None else large
    colors = {"likelihood_weighting": SERIES[0], "rejection": SERIES[1]}
    names = {"likelihood_weighting": "Likelihood weighting", "rejection": "Rejection sampling"}

    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    _style(a, "both")
    for method, color in colors.items():
        for size, style in ((small, "-"), (large, (0, (4, 2)))):
            sub = summary[(summary["method"] == method) & (summary["evidence_size"] == size)].sort_values("n_samples")
            a.plot(sub["n_samples"], sub["mean_abs_error"], color=color, linewidth=2, linestyle=style,
                   marker="o", markersize=5, markeredgecolor=SURFACE, markeredgewidth=1.5)
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xlabel("Samples drawn")
    a.set_ylabel("Mean absolute error in P(at risk)")
    a.set_title("Accuracy per sample budget", loc="left", fontsize=11)
    handles = [Line2D([], [], color=c, linewidth=2, label=names[m]) for m, c in colors.items()]
    handles += [
        Line2D([], [], color=MUTED, linewidth=2, linestyle="-", label=f"{small} evidence variables"),
        Line2D([], [], color=MUTED, linewidth=2, linestyle=(0, (4, 2)), label=f"{large} evidence variables"),
    ]
    _legend(a, handles=handles, loc="lower left")

    _style(b, "both")
    budget = summary["n_samples"].max()
    for method, color in colors.items():
        sub = summary[(summary["method"] == method) & (summary["n_samples"] == budget)].sort_values("evidence_size")
        b.plot(sub["evidence_size"], sub["mean_efficiency"], color=color, linewidth=2, marker="o", markersize=5,
               markeredgecolor=SURFACE, markeredgewidth=1.5, label=names[method])
    b.set_yscale("log")
    b.set_xlabel("Number of evidence variables")
    b.set_ylabel("Useful samples (share of samples drawn)")
    b.set_title("Efficiency collapses for rejection sampling", loc="left", fontsize=11)
    _legend(b, loc="lower left")
    _save(fig, path)
