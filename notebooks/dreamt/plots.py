"""Shared colours, matplotlib style and plot helpers, so every notebook looks the same.

Colours are colour-blind-safe; each entity (sex, stage, severity group) keeps the same colour everywhere.
"""
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import NullLocator

from .config import SEVERITY_ORDER

INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
SINGLE = "#2a78d6"  # charts with a single series
SEX_COLORS = {"F": "#2a78d6", "M": "#eb6834"}
SEX_LABELS = {"F": "Female", "M": "Male"}
SEVERITY_COLORS = dict(zip(SEVERITY_ORDER, ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]))  # light -> dark = worse
STAGE_COLORS = {"W": "#eb6834", "N1": "#86b6ef", "N2": "#2a78d6", "N3": "#104281", "R": "#1baf7a"}  # deeper = darker
DIVERGING = LinearSegmentedColormap.from_list("blue_gray_red", ["#2a78d6", "#f0efec", "#e34948"])
SEQUENTIAL = LinearSegmentedColormap.from_list("blues", ["#fcfcfb", "#cde2fb", "#3987e5", "#0d366b"])

# Display names for the clinical variables of participant_info.csv
LABELS = {"AGE": "Age (years)", "BMI": "BMI (kg/m²)", "AHI": "AHI (events/h)",
          "OAHI": "Obstructive AHI (events/h)", "MEAN_SAO2": "Mean SaO₂ (%)",
          "AROUSAL_INDEX": "Arousal index (events/h)", "MALE": "Male sex"}
SHORT = {"AGE": "Age", "BMI": "BMI", "AHI": "AHI", "OAHI": "OAHI", "MEAN_SAO2": "Mean SaO₂",
         "AROUSAL_INDEX": "Arousal idx", "MALE": "Male sex"}


def set_style() -> None:
    """Apply the shared matplotlib style (call once at the top of each notebook)."""
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "figure.dpi": 110, "font.size": 9,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK, "axes.titlesize": 10,
        "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "axes.axisbelow": True,
        "grid.color": GRID, "grid.linewidth": 0.6,
        "xtick.color": AXIS, "ytick.color": AXIS, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
        "legend.frameon": False, "lines.linewidth": 2,
    })


def corr_heatmap(ax, rho, pval=None, labels=None):
    """Annotated correlation heatmap (blue = negative, gray = 0, red = positive); '*' marks p < 0.05."""
    labels = labels or {}
    im = ax.imshow(rho.to_numpy(dtype=float), cmap=DIVERGING, vmin=-1, vmax=1)
    ax.set_xticks(range(rho.shape[1]), [labels.get(c, c) for c in rho.columns], rotation=40, ha="right")
    ax.set_yticks(range(rho.shape[0]), [labels.get(r, r) for r in rho.index])
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i in range(rho.shape[0]):
        for j in range(rho.shape[1]):
            r = rho.iat[i, j]
            star = "*" if pval is not None and pval.iat[i, j] < 0.05 else ""
            ax.text(j, i, f"{r:.2f}{star}", ha="center", va="center", fontsize=8,
                    color="white" if abs(r) > 0.6 else INK)
    return im


def use_ahi_scale(ax, which: str = "y") -> None:
    """Symmetric-log AHI axis (linear below 5, log above) with the severity cut-offs as dotted lines."""
    ticks = [0, 5, 15, 30, 60, 120]
    axis = ax.yaxis if which == "y" else ax.xaxis
    (ax.set_yscale if which == "y" else ax.set_xscale)("symlog", linthresh=5, linscale=0.5)
    (ax.set_yticks if which == "y" else ax.set_xticks)(ticks, [str(t) for t in ticks])
    axis.set_minor_locator(NullLocator())
    line = ax.axhline if which == "y" else ax.axvline
    for cut in (5, 15, 30):
        line(cut, color=MUTED, lw=0.8, ls=":", zorder=0)
