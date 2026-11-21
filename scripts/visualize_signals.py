"""Plot ONE DREAMT wearable CSV, with PSG sleep and respiratory annotations.

Install: python3 -m pip install numpy pandas matplotlib
Examples (from the project root):
    python3 scr/visualize_signals.py data/data_64Hz/S002_whole_df.csv
    python3 scr/visualize_signals.py data/data_64Hz/S002_whole_df.csv --start 3600 --duration 120
    python3 scr/visualize_signals.py data/data_64Hz/S002_whole_df.csv --whole-night
    python3 scr/visualize_signals.py data/data_64Hz/S002_whole_df.csv --save /tmp/signals.png --no-show

Times are seconds from recording start. Input files are never modified.
No filtering, interpolation, unit conversion or artifact removal is performed.
Long views show min/max envelopes (display aggregation, NOT resampling).
IBI units follow Metadata.txt and still need verification before analysis.
Missing event annotations are displayed separately from explicit zero values.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


SIGNALS = {
    "BVP": "BVP (a.u.)", "HR": "HR (bpm)",
    "IBI": "IBI (ms)*", "EDA": "EDA (µS)", "TEMP": "TEMP (°C)",
    "ACC_X": "ACC X (1/64 g)", "ACC_Y": "ACC Y (1/64 g)",
    "ACC_Z": "ACC Z (1/64 g)",
}
STAGES = {"P": "#bdbdbd", "W": "#f2c14e", "R": "#b65fcf",
          "N1": "#a6cee3", "N2": "#3686be", "N3": "#193f78",
          "Missing": "#eeeeee"}
EVENTS = {"Obstructive_Apnea": "#d73027", "Central_Apnea": "#4575b4",
          "Mixed_Apnea": "#984ea3", "Hypopnea": "#f59b23",
          "Multiple_Events": "#795548"}


def _runs(values, times, final_end):
    """Yield half-open constant-label intervals, splitting at timing gaps."""
    edges = np.r_[0, np.flatnonzero(
        (values[1:] != values[:-1]) | (np.diff(times) > 1.5 / 64)) + 1, len(values)]
    for left, right in zip(edges[:-1], edges[1:]):
        end = min(times[right - 1] + 1 / 64, final_end)
        yield values[left], float(times[left]), float(end)


def _append_run(target, value, start, end):
    if target and target[-1][0] == value and abs(target[-1][2] - start) < 1e-8:
        target[-1] = (value, target[-1][1], end)
    else:
        target.append((value, start, end))


def visualize_file(csv_path, *, start=0.0, duration=300.0, max_points=6000,
                   save=None, show=True):
    """Return a Matplotlib figure for one CSV; duration=None shows to EOF.

    Reads in chunks, retaining at most max_points display bins per signal
    plus annotation transitions. Pan/zoom uses the displayed resolution;
    call again with a shorter duration to inspect individual BVP pulses.
    """
    path = Path(csv_path)
    if not path.is_file() or path.suffix.lower() != ".csv":
        raise ValueError(f"Expected one existing CSV file: {path}")
    if not np.isfinite(start) or start < 0:
        raise ValueError("start must be finite and nonnegative")
    if duration is not None and (not np.isfinite(duration) or duration <= 0):
        raise ValueError("duration must be finite and positive")
    if max_points < 2:
        raise ValueError("max_points must be at least 2")
    columns = pd.read_csv(path, nrows=0).columns
    if "TIMESTAMP" not in columns or "Sleep_Stage" not in columns:
        raise ValueError("CSV must contain TIMESTAMP and Sleep_Stage")
    signals = [c for c in SIGNALS if c in columns]
    events = [c for c in EVENTS if c in columns]
    if not signals:
        raise ValueError("No supported E4 signal columns found")
    # Read only the tail to determine the displayed endpoint, even for huge files.
    with path.open("rb") as stream:
        stream.seek(0, 2)
        size = stream.tell()
        stream.seek(max(0, size - 65536))
        last = stream.read().decode("utf-8").strip().splitlines()[-1]
    final_time = float(last.split(",")[list(columns).index("TIMESTAMP")]) + 1 / 64
    end = final_time if duration is None else min(start + duration, final_time)
    if end <= start:
        raise ValueError("Requested interval is outside the recording")
    width = max(1 / 64, (end - start) / max_points)
    parts = []
    annotations = {c: [] for c in ["Sleep_Stage", *events]}
    previous = None
    for chunk in pd.read_csv(path, usecols=["TIMESTAMP", *signals, *annotations],
                             chunksize=200_000):
        times = pd.to_numeric(chunk["TIMESTAMP"], errors="raise").to_numpy()
        if (not np.isfinite(times).all() or (np.diff(times) <= 0).any()
                or (previous is not None and times[0] <= previous)):
            raise ValueError("Timestamps must be finite and strictly increasing")
        previous = times[-1]
        selected = chunk.loc[(times >= start) & (times < end)].copy()
        if not selected.empty:
            t = selected["TIMESTAMP"].to_numpy(dtype=float)
            selected[signals] = selected[signals].apply(pd.to_numeric, errors="raise")
            selected[signals] = selected[signals].replace([np.inf, -np.inf], np.nan)
            bins = np.floor((t - start) / width).astype(int)
            parts.append(selected[signals].groupby(bins).agg(["min", "max", "sum", "count"]))
            for name in annotations:
                if name == "Sleep_Stage":
                    values = selected[name].fillna("Missing").astype(str).str.strip().to_numpy()
                else:
                    numeric = pd.to_numeric(selected[name], errors="raise")
                    if not numeric.dropna().isin([0, 1]).all():
                        raise ValueError(f"{name}: expected 0, 1 or missing annotations")
                    values = numeric.fillna(-1).to_numpy()
                for value, left, right in _runs(values, t, end):
                    _append_run(annotations[name], value, left, right)
        if times[-1] >= end:
            break
    if not parts:
        raise ValueError("No samples in the requested interval")
    combined = pd.concat(parts)
    grouped = combined.groupby(level=0)
    display_bins = np.arange(int(np.floor((end - start) / width)) + 1)
    x = (display_bins * width + start + width / 2) / 60
    fig, axes = plt.subplots(2 + len(signals), 1, sharex=True,
                             figsize=(16, 3 + 1.5 * len(signals)),
                             gridspec_kw={"height_ratios": [0.7, max(1, len(events) * .3)] + [1] * len(signals)})
    stage_ax, event_ax = axes[:2]
    for stage, left, right in annotations["Sleep_Stage"]:
        stage_ax.broken_barh([(left / 60, (right - left) / 60)], (0, 1),
                             facecolors=STAGES.get(stage, "#222222"))
    present = {s for s, _, _ in annotations["Sleep_Stage"]}
    stage_ax.legend(handles=[Patch(color=STAGES.get(s, "#222222"), label=s)
                             for s in [*STAGES, *sorted(present - STAGES.keys())] if s in present],
                    loc="lower left", bbox_to_anchor=(0, 1), ncol=8, fontsize=8)
    stage_ax.set(ylabel="Sleep stage", yticks=[], ylim=(0, 1))
    for row, name in enumerate(events):
        for value, left, right in annotations[name]:
            if value != 0:
                event_ax.broken_barh([(left / 60, (right - left) / 60)], (row - .35, .7),
                                     facecolors=EVENTS[name] if value == 1 else "#e5e5e5")
    event_ax.set(yticks=range(len(events)),
                 yticklabels=[n.replace("_", " ") for n in events],
                 ylim=(-.6, max(.6, len(events) - .4)))
    event_ax.tick_params(axis="y", labelsize=8)
    event_ax.set_title("Respiratory annotations: colour = event; grey = missing; white = 0",
                       fontsize=9, loc="left")
    if not events:
        event_ax.text(.5, .5, "No respiratory annotation columns", transform=event_ax.transAxes)
    for ax, name in zip(axes[2:], signals):
        low = combined[(name, "min")].groupby(level=0).min().reindex(display_bins)
        high = combined[(name, "max")].groupby(level=0).max().reindex(display_bins)
        count = combined[(name, "count")].groupby(level=0).sum().reindex(display_bins)
        total = combined[(name, "sum")].groupby(level=0).sum().reindex(display_bins)
        mean = total / count.replace(0, np.nan)
        ax.fill_between(x, low, high, color="#347fa3", alpha=.35, linewidth=0)
        ax.plot(x, mean, color="#195777", linewidth=.65)
        ax.set_ylabel(SIGNALS[name], fontsize=9)
        ax.grid(alpha=.2)
        if count.sum() == 0:
            ax.text(.5, .5, "No valid samples", transform=ax.transAxes, ha="center")
    axes[-1].set(xlabel="Time from recording start (minutes)", xlim=(start / 60, end / 60))
    fig.suptitle(f"{path.stem} | {start:g}–{end:g} s | mean line + min–max envelope", fontsize=12)
    fig.text(.01, .008, "Raw values; gaps are not interpolated. *IBI unit from Metadata.txt (verify before analysis). "
             f"Display bin: {width:g} s. Reload a shorter interval for pulse detail.", fontsize=8)
    fig.tight_layout(rect=(0, .025, 1, .97))
    if save:
        fig.savefig(save, dpi=160, bbox_inches="tight")
    if show:
        plt.show()
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv_path", type=Path)
    parser.add_argument("--start", type=float, default=0, help="Start in seconds (default: 0)")
    parser.add_argument("--duration", type=float, default=300, help="Window in seconds (default: 300)")
    parser.add_argument("--whole-night", action="store_true", help="Show from --start to recording end")
    parser.add_argument("--max-points", type=int, default=6000)
    parser.add_argument("--save", type=Path, help="Output PNG/PDF/SVG path")
    parser.add_argument("--no-show", action="store_true", help="Do not open a plotting window")
    args = parser.parse_args()
    try:
        visualize_file(args.csv_path, start=args.start,
                       duration=None if args.whole_night else args.duration,
                       max_points=args.max_points, save=args.save, show=not args.no_show)
    except (ValueError, OSError) as exc:
        parser.exit(2, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
