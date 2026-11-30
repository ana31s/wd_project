"""Figures for exploratory logistic regression and descriptive hypertension comparisons."""

import matplotlib.pyplot as plt
import numpy as np

from src.analysis.plots import axis_label
from src.analysis.regression import CLASS_LABELS, TARGET


def plot_cv(table):
    fig, ax = plt.subplots(layout="constrained")
    ax.errorbar(table["lambda"], table["mean_log_loss"], yerr=table["sd_log_loss"],
                fmt="o-", markersize=3, capsize=2, label="Fold mean ± SD")
    ax.axvline(table.loc[table["selected"], "lambda"].iloc[0], linestyle="--",
               color="tab:orange", label="Selected λ")
    ax.set(xscale="log", xlabel="L1 strength (λ)", ylabel="Validation log loss")
    ax.legend()
    return fig


def plot_stability(table):
    ordered = table.sort_values("selection_frequency")
    fig, ax = plt.subplots(figsize=(10, max(3, .33 * len(table))), layout="constrained")
    ax.barh(ordered["feature"], 100 * ordered["selection_frequency"], color="#0072B2")
    ax.set(xlabel="Selected among successful bootstrap fits (%)", xlim=(0, 100))
    return fig


def plot_forest(table, physiological):
    rows = table.loc[table["feature"].ne("Intercept")].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(10, max(3, .55 * len(rows))), layout="constrained")
    for category, color in [("Physiological", "#0072B2"), ("Demographic", "#D55E00")]:
        mask = rows["feature"].isin(physiological)
        part = rows.loc[mask if category == "Physiological" else ~mask]
        if len(part):
            odds = part["adjusted_or"].to_numpy()
            ax.errorbar(odds, part.index, xerr=[odds - part["nominal_ci_low"],
                        part["nominal_ci_high"] - odds], fmt="o", capsize=4,
                        color=color, label=category)
    ax.set_yticks(rows.index, [f"{row.feature} ({row.interpretation})" for row in rows.itertuples()])
    ax.invert_yaxis()
    ax.axvline(1, color=".4", linestyle="--")
    ax.set(xscale="log", xlabel="Adjusted odds ratio for AHI ≥15",
           title="Exploratory post-selection adjusted ORs · nominal 95% intervals")
    ax.legend()
    return fig


def plot_roc(roc, auc):
    fig, ax = plt.subplots(layout="constrained")
    ax.plot(roc["fpr"], roc["tpr"], label=f"Apparent ROC-AUC = {auc:.3f}")
    ax.plot([0, 1], [0, 1], "--", color=".5")
    ax.set(xlabel="False positive rate", ylabel="True positive rate",
           title="In-sample ROC curve — apparent performance")
    ax.legend()
    return fig


def plot_confusion(counts):
    fig, ax = plt.subplots(layout="constrained")
    values = counts[list(CLASS_LABELS)].to_numpy()
    im = ax.imshow(values, cmap="Blues")
    ax.set_xticks([0, 1], CLASS_LABELS)
    ax.set_yticks([0, 1], CLASS_LABELS)
    ax.set(xlabel="Predicted AHI class", ylabel="True AHI class", title="In-sample confusion matrix")
    for (row, col), value in np.ndenumerate(values):
        ax.text(col, row, str(value), ha="center", va="center",
                color="white" if value > values.max() / 2 else "black")
    fig.colorbar(im, ax=ax, label="Participants")
    return fig


def plot_hypertension(frame, feature, unit, *, by_ahi=False):
    levels = [("reported", "Reported"), ("not_reported", "Not reported")]
    strata = [(0, CLASS_LABELS[0]), (1, CLASS_LABELS[1])] if by_ahi else [(None, "All AHI groups")]
    fig, axes = plt.subplots(1, len(strata), squeeze=False, figsize=(5 * len(strata), 4),
                             sharey=True, layout="constrained")
    rng = np.random.default_rng(42)
    for ax, (target, title) in zip(axes[0], strata):
        subset = frame if target is None else frame.loc[frame[TARGET].eq(target)]
        labels = []
        for position, (status, label) in enumerate(levels, 1):
            values = subset.loc[subset["hypertension_status"].eq(status), feature].dropna()
            labels.append(f"{label}\n(n={len(values)})")
            if len(values):
                ax.boxplot([values], positions=[position], showfliers=False, widths=.38, manage_ticks=False)
                ax.scatter(position + rng.uniform(-.10, .10, len(values)), values,
                           color=["#0072B2", "#D55E00"][position - 1], alpha=.60, s=17)
        ax.set_xticks([1, 2], labels)
        ax.set(xlim=(.5, 2.5), title=title)
    axes[0, 0].set_ylabel(axis_label(feature, unit))
    fig.suptitle("Selected feature by reported hypertension history")
    return fig
