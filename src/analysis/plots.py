"""Visualize filtered patient-level AHI associations."""

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import to_rgba
import numpy as np

from src.analysis.association import GROUPS, paired_values

COLORS = {"<15": "#0072B2", ">=15": "#D55E00", "<5": "#0072B2", "5-<15": "#6F3C98"}
OUTLINES = {"<15": "-", ">=15": "-.", "<5": "-", "5-<15": ":"}
LABELS = {"<15": "<15", ">=15": "≥15", "<5": "<5", "5-<15": "5–<15"}


def axis_label(feature, unit):
    return f"{feature} ({unit})" if unit else feature


def number(value):
    return f"{value:.3g}" if np.isfinite(value) else "unavailable"


def plot_group_distribution(frame, feature, unit, grouping, *, density=True):
    """Overlay common-bin histograms or show grouped bars for few unique values."""
    fig, axis = plt.subplots(figsize=(9, 4), layout="constrained")
    levels = GROUPS[grouping]
    values = [frame.loc[frame[grouping].eq(level), feature].dropna().to_numpy(dtype=float)
              for level in levels]
    unique = np.unique(np.concatenate(values))
    discrete = 0 < len(unique) <= 5
    edges = None
    if len(unique) and not discrete:
        combined = np.concatenate(values)
        q25, q75 = np.percentile(combined, [25, 75])
        span = combined.max() - combined.min()
        sturges = int(np.ceil(np.log2(len(combined)) + 1))
        width = 2 * (q75 - q25) / np.cbrt(len(combined))
        fd = 0
        if width > 0:
            fd = 30 if width <= span / 30 else int(np.ceil(span / width))
        edges = np.linspace(combined.min(), combined.max(), min(30, max(sturges, fd)) + 1)
        edges = np.unique(edges)
    handles = []
    for index, (level, observations) in enumerate(zip(levels, values)):
        color = COLORS[level]
        label = f"AHI {LABELS[level]} · n={len(observations)}"
        if not len(observations):
            handles.append(Line2D([], [], color=color, marker="o", linestyle="", label=label))
            continue
        if discrete:
            counts = np.array([(observations == value).sum() for value in unique])
            heights = counts / len(observations) if density else counts
            width = np.min(np.diff(unique)) / (len(levels) + 1) if len(unique) > 1 else .2
            offset = (index - (len(levels) - 1) / 2) * width
            bars = axis.bar(unique + offset, heights, width=width, color=to_rgba(color, .23),
                            edgecolor=color, linewidth=1.3, label=label)
            handles.append(bars)
        else:
            heights, _ = np.histogram(observations, bins=edges, density=density)
            axis.stairs(heights, edges, fill=True, color=to_rgba(color, .15), linewidth=0, zorder=1)
            axis.stairs(heights, edges, color=color, linewidth=2,
                        linestyle=OUTLINES[level], zorder=2)
            handles.append(Line2D([], [], color=color, linewidth=2,
                                  linestyle=OUTLINES[level], label=label))
        axis.axvline(np.mean(observations), color=color, linewidth=1.4, zorder=3)
        axis.axvline(np.median(observations), color=color, linewidth=1.4, linestyle="--", zorder=3)
    if len(unique):
        handles.extend([Line2D([], [], color=".25", label="Mean"),
                        Line2D([], [], color=".25", linestyle="--", label="Median")])
    else:
        axis.text(.5, .5, "No available values", ha="center", transform=axis.transAxes)
    ylabel = ("Within-group proportion" if discrete else "Density") if density else "Participants"
    axis.set(xlabel=axis_label(feature, unit), ylabel=ylabel,
             title=("Grouped bars for discrete values" if discrete else "Overlapping distributions") +
             (" · binary AHI" if grouping == "ahi_binary" else " · three-category AHI"))
    axis.legend(handles=handles)
    return fig


def plot_ahi_scatter(frame, feature, unit, result):
    fig, axis = plt.subplots(figsize=(8, 4), layout="constrained")
    pairs = paired_values(frame, feature)
    axis.scatter(pairs["ahi"], pairs[feature], alpha=.55, s=26, edgecolors="none")
    if pairs.empty:
        axis.text(.5, .5, "No available pairs", ha="center", transform=axis.transAxes)
    axis.set(xlabel="AHI (events/hour)", ylabel=axis_label(feature, unit),
             title=f"Spearman ρ={number(result['rho'])} · p={number(result['p_raw'])} · "
                   f"FDR p={number(result['p_fdr'])} · n={result['n']}")
    return fig


def plot_gender(cells, result):
    grouping = result["grouping"]
    levels = GROUPS[grouping]
    values = cells.loc[cells["grouping"].eq(grouping)]
    counts = values.pivot(index="ahi_group", columns="GENDER", values="observed").reindex(levels).fillna(0)
    fig, axis = plt.subplots(figsize=(8, 4), layout="constrained")
    if counts.shape[1]:
        counts.plot.bar(ax=axis, stacked=True, rot=0)
        axis.legend(title="GENDER")
    else:
        axis.text(.5, .5, "No available gender and AHI pairs", ha="center", transform=axis.transAxes)
    axis.set_xticks(range(len(levels)), [f"{LABELS[level]}\n(n={int(counts.loc[level].sum())})"
                                        for level in levels])
    status = " · use caution" if result["caution"] else ""
    axis.set(xlabel="AHI group", ylabel="Participants",
             title=f"Pearson χ²={number(result['chi_square'])} · Cramér’s V={number(result['cramers_v'])}"
                   f"\np={number(result['p_raw'])} · FDR p={number(result['p_fdr'])}{status}")
    return fig
