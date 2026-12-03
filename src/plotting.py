"""Publication-grade Plotly and Matplotlib/Seaborn helpers for WMT26 analysis."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import seaborn as sns

sns.set_theme(style="whitegrid", context="notebook")


def _ensure_parent(path: str | Path) -> Path:
    """Create parent directories for an output figure path if they do not exist yet."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def plot_volume_illusion(
    sizes: Sequence[int],
    labels: Sequence[str],
    indomain_bleu: Sequence[float],
    ood_cesa: Sequence[float],
    ood_comet: Sequence[float],
    out_html: str | Path = "outputs/figures/exp3_volume_illusion.html",
) -> go.Figure:
    """Dual-axis Plotly chart contrasting dataset size against In-Domain BLEU vs OOD cESA/COMET."""
    fig = go.Figure()
    fig.add_trace(go.Bar(x=list(labels), y=list(sizes), name="Dataset Size (pairs)", opacity=0.35, yaxis="y"))
    fig.add_trace(go.Scatter(x=list(labels), y=list(indomain_bleu), name="In-Domain BLEU", mode="lines+markers", yaxis="y2"))
    fig.add_trace(go.Scatter(x=list(labels), y=list(ood_cesa), name="OOD FLORES cESA", mode="lines+markers", yaxis="y2"))
    fig.add_trace(go.Scatter(x=list(labels), y=[c * 100 for c in ood_comet], name="OOD COMET-22 (x100)", mode="lines+markers", yaxis="y2"))
    fig.update_layout(
        title="The Volume Illusion: Dataset Size vs. OOD Translation Quality",
        yaxis={"title": "Training Pairs"},
        yaxis2={"title": "Quality Score (0-100)", "overlaying": "y", "side": "right"},
        template="plotly_white",
    )
    fig.write_html(str(_ensure_parent(out_html)))
    png_path = Path(out_html).with_suffix(".png")
    mfig, ax1 = plt.subplots(figsize=(8.5, 4.6), dpi=160)
    x = np.arange(len(labels))
    ax1.bar(x, sizes, alpha=0.35, color="#4C72B0", label="Dataset Size (pairs)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Training Pairs")
    ax2 = ax1.twinx()
    ax2.plot(x, indomain_bleu, marker="o", label="In-Domain BLEU", color="#DD8452")
    ax2.plot(x, ood_cesa, marker="s", label="OOD FLORES cESA", color="#55A868", linewidth=2.2)
    ax2.plot(x, [c * 100 for c in ood_comet], marker="^", linestyle="--", label="OOD COMET-22 (x100)", color="#C44E52")
    ax2.set_ylabel("Quality Score (0-100)")
    ax1.set_title("The Volume Illusion: Dataset Size vs. OOD Translation Quality")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="lower right", fontsize=8)
    mfig.tight_layout()
    mfig.savefig(_ensure_parent(png_path))
    plt.close(mfig)
    return fig


def plot_incremental_waterfall(
    stages: Sequence[str],
    scores: Sequence[float],
    ci_halfwidths: Sequence[float] | None = None,
    metric_name: str = "OOD cESA (0-100)",
    out_png: str | Path = "outputs/figures/exp2_incremental_waterfall.png",
) -> Path:
    """Bar + delta progression chart for L0 -> L1 -> L2 -> L3 -> L3+Harness."""
    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=160)
    x = np.arange(len(stages))
    yerr = list(ci_halfwidths) if ci_halfwidths is not None else None
    bars = ax.bar(x, scores, yerr=yerr, capsize=4, color=sns.color_palette("viridis", len(stages)))
    ax.set_xticks(x)
    ax.set_xticklabels(stages, rotation=15, ha="right")
    ax.set_ylabel(metric_name)
    ax.set_title(f"Incremental Pipeline Gains (Fixed Model & Data) — {metric_name}")
    for i, bar in enumerate(bars):
        delta = "" if i == 0 else f" ({scores[i] - scores[i - 1]:+.1f})"
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.8, f"{scores[i]:.1f}{delta}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    out = _ensure_parent(out_png)
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_interaction_slopes(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    hue_col: str,
    title: str,
    out_png: str | Path,
) -> Path:
    """Non-parallel interaction slope plot for Two-Way ANOVA visualization."""
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=160)
    sns.pointplot(data=df, x=x_col, y=y_col, hue=hue_col, markers="o", linestyles="-", ax=ax)
    ax.set_title(title)
    fig.tight_layout()
    out = _ensure_parent(out_png)
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_threshold_sensitivity(
    thresholds: Sequence[float],
    mcc: Sequence[float],
    precision: Sequence[float],
    recall: Sequence[float],
    submitted_threshold: float,
    optimal_threshold: float,
    title: str = "WMT26 Figure 4 Replication: Task 2 -> Task 3 Threshold Sensitivity",
    out_png: str | Path = "outputs/figures/wmt26_fig4_threshold_sensitivity.png",
) -> Path:
    """Replicate WMT26 Figure 4 (MCC, Precision, Recall across Task 2 score thresholds)."""
    fig, ax = plt.subplots(figsize=(8.5, 4.5), dpi=160)
    ax.plot(thresholds, mcc, label="MCC", linewidth=2.2)
    ax.plot(thresholds, precision, label="Precision", linestyle="-.")
    ax.plot(thresholds, recall, label="Recall", linestyle=":")
    ax.axvline(submitted_threshold, color="red", linestyle="--", label=f"Submitted ({submitted_threshold:.1f})")
    ax.axvline(optimal_threshold, color="blue", linestyle="--", label=f"Optimal ({optimal_threshold:.1f})")
    ax.set_xlabel("Task 2 cESA Score Threshold (>=)")
    ax.set_ylabel("Metric Value")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    out = _ensure_parent(out_png)
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_attribution_donut(
    contributions: dict[str, float],
    title: str = "Shapley R² Variance Attribution Across MT Factors",
    out_html: str | Path = "outputs/figures/exp7_attribution_donut.html",
) -> go.Figure:
    """Donut chart displaying % of explained variance by Genetics, Learning, Environment, Harness."""
    fig = go.Figure(
        data=[
            go.Pie(
                labels=list(contributions.keys()),
                values=list(contributions.values()),
                hole=0.45,
                textinfo="label+percent",
            )
        ]
    )
    fig.update_layout(title=title, template="plotly_white")
    fig.write_html(str(_ensure_parent(out_html)))
    png_path = Path(out_html).with_suffix(".png")
    mfig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=160)
    vals = [max(0.0, float(v)) for v in contributions.values()]
    ax.pie(
        vals,
        labels=list(contributions.keys()),
        autopct="%1.1f%%",
        startangle=140,
        wedgeprops={"width": 0.45},
    )
    ax.set_title(title)
    mfig.tight_layout()
    mfig.savefig(_ensure_parent(png_path))
    plt.close(mfig)
    return fig
