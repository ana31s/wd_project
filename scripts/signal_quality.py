"""Review artifacts in one DREAMT 64 Hz CSV. Requires numpy, pandas, matplotlib.

Example from the project root:
    qc = analyze_file("data/data_64Hz_preprocessed/S050_whole_df.csv")
    fig = plot_distributions(qc)
    if not qc.flags.empty:
        fig = plot_event(qc, qc.flags.iloc[0])

Flags are review candidates. Pass selected flag rows to summarize() or
plot_distributions() to see the effect of masking those intervals.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


AXES = ("ACC_X", "ACC_Y", "ACC_Z")
CHANNELS = ("HR", "EDA", "TEMP", "ACC", "BVP")
COLUMNS = ("TIMESTAMP", "Sleep_Stage", "HR", "EDA", "TEMP", "BVP", *AXES)
STAGES = {"REM": ("R",), "NREM": ("N1", "N2", "N3")}
UNITS = {"HR": "bpm", "EDA": "µS", "TEMP": "°C", "ACC": "g", "BVP": "a.u."}
FLAG_COLUMNS = ("signal", "reason", "start_s", "end_s", "duration_s")


@dataclass(frozen=True)
class QualityConfig:
    """Exploratory flag thresholds in physical units and seconds."""

    grid_hz: int = 64
    acc_counts_per_g: float = 64
    hr_jump_bpm: float = 20
    eda_jump_us: float = 1
    temp_jump_c: float = 1
    hr_flat_s: float = 60
    temp_flat_s: float = 120
    eda_low_us: float = 0.02
    eda_low_s: float = 30
    acc_zero_s: float = 1
    acc_rail_g: float = 127 / 64
    acc_rail_s: float = 0.25
    acc_peak_g: float = 2.5
    bvp_flat_s: float = 2


@dataclass
class QualityResult:
    data: pd.DataFrame
    flags: pd.DataFrame
    grid_hz: int


def _intervals(mask, times, step):
    """Yield row spans [left, right), splitting at recording gaps."""
    mask = np.asarray(mask, dtype=bool)
    breaks = np.diff(times) > 1.5 * step
    starts = mask & np.r_[True, ~mask[:-1] | breaks]
    ends = mask & np.r_[~mask[1:] | breaks, True]
    yield from zip(np.flatnonzero(starts), np.flatnonzero(ends) + 1)


def _changes(values, times, step, native_hz, grid_hz):
    """Compare points one native sample period apart on the released grid."""
    lag = round(grid_hz / native_hz)
    delta = np.full(len(values), np.nan)
    with np.errstate(invalid="ignore"):
        delta[lag:] = values[lag:] - values[:-lag]
    # Detect gaps anywhere inside the comparison period.
    contiguous = np.r_[0, np.cumsum(np.diff(times) > 1.5 * step)]
    delta[lag:][contiguous[lag:] != contiguous[:-lag]] = np.nan
    return delta


def analyze_file(csv_path, config=QualityConfig()):
    """Read one raw or sleep-only CSV and return normalized data and flags."""
    return analyze_recording(pd.read_csv(csv_path, usecols=list(COLUMNS)), config)


def analyze_recording(frame, config=QualityConfig()):
    """Analyze a DataFrame without changing it. Flags use half-open times."""
    if config.grid_hz <= 0 or config.grid_hz % 4 or config.acc_counts_per_g <= 0:
        raise ValueError("Use a positive grid_hz divisible by 4 and positive ACC scale.")
    data = frame.loc[:, list(COLUMNS)].copy()
    numeric = [column for column in COLUMNS if column != "Sleep_Stage"]
    data[numeric] = data[numeric].apply(pd.to_numeric, errors="coerce")
    times = data["TIMESTAMP"].to_numpy()
    step = 1 / config.grid_hz
    increments = np.diff(times)
    if (
        not np.isfinite(times).all()
        or (increments <= 0).any()
        or not np.allclose(increments / step, np.rint(increments / step), atol=0.001, rtol=0)
    ):
        raise ValueError("TIMESTAMP must increase on the configured grid; gaps are allowed.")

    stages = (*STAGES["REM"], *STAGES["NREM"])
    data = data.loc[data["Sleep_Stage"].isin(stages)].reset_index(drop=True)
    if data.empty:
        raise ValueError("No REM or NREM samples found.")
    times = data["TIMESTAMP"].to_numpy()
    axes = data[list(AXES)].to_numpy() / config.acc_counts_per_g
    data[list(AXES)] = axes
    data["ACC"] = np.linalg.norm(axes, axis=1)

    records = []

    def flag(signal, reason, mask, min_seconds=0):
        for left, right in _intervals(mask, times, step):
            duration = (right - left) * step
            if duration >= min_seconds:
                records.append((signal, reason, times[left], times[right - 1] + step, duration))

    for signal in CHANNELS:
        flag(signal, "nonfinite", ~np.isfinite(data[signal]))

    flag("HR", "nonpositive", data["HR"] <= 0)
    flag("EDA", "negative", data["EDA"] < 0)
    flag("EDA", "sustained_low", data["EDA"].between(0, config.eda_low_us), config.eda_low_s)
    flag("ACC", "all_axes_zero", (axes == 0).all(axis=1), config.acc_zero_s)
    flag("ACC", "axis_near_limit", (np.abs(axes) >= config.acc_rail_g).any(axis=1),
         config.acc_rail_s)
    flag("ACC", "high_magnitude", data["ACC"] >= config.acc_peak_g)

    jump_rules = (
        ("HR", 1, config.hr_jump_bpm),
        ("EDA", 4, config.eda_jump_us),
        ("TEMP", 4, config.temp_jump_c),
    )
    for signal, native_hz, threshold in jump_rules:
        delta = _changes(data[signal].to_numpy(), times, step, native_hz, config.grid_hz)
        flag(signal, "abrupt_change", np.abs(delta) >= threshold)

    flat_rules = (("HR", config.hr_flat_s), ("TEMP", config.temp_flat_s),
                  ("BVP", config.bvp_flat_s))
    for signal, min_seconds in flat_rules:
        values = data[signal].to_numpy()
        finite = np.isfinite(values)
        boundaries = np.r_[0, np.flatnonzero(
            (values[1:] != values[:-1]) | (np.diff(times) > 1.5 * step)
        ) + 1, len(values)]
        starts, ends = boundaries[:-1], boundaries[1:]
        long_runs = finite[starts] & ((ends - starts) * step >= min_seconds)
        for left, right in zip(starts[long_runs], ends[long_runs]):
            duration = (right - left) * step
            records.append((signal, "flat", times[left], times[right - 1] + step, duration))

    flags = pd.DataFrame(records, columns=FLAG_COLUMNS)
    flags = flags.sort_values(["start_s", "signal", "reason"], ignore_index=True)
    return QualityResult(data, flags, config.grid_hz)


def _usable_values(qc, signal, accepted_flags):
    values = qc.data[signal].to_numpy(dtype=float, copy=True)
    values[~np.isfinite(values)] = np.nan
    if signal == "HR":
        values[values <= 0] = np.nan
    if signal == "EDA":
        values[values < 0] = np.nan
    if accepted_flags is not None:
        times = qc.data["TIMESTAMP"].to_numpy()
        intervals = accepted_flags.loc[accepted_flags["signal"].eq(signal)]
        for event in intervals.itertuples(index=False):
            left, right = times.searchsorted([event.start_s, event.end_s])
            values[left:right] = np.nan
    return values


def _stage_masks(data):
    yield "all_sleep", np.ones(len(data), dtype=bool)
    for stage, labels in STAGES.items():
        yield stage, data["Sleep_Stage"].isin(labels).to_numpy()


def summarize(qc, accepted_flags=None):
    """Return features and coverage by stage and signal.

    Nonfinite values, HR <= 0 and EDA < 0 are always excluded.
    Remaining flags are excluded only when passed as accepted_flags.
    """
    rows = []
    for signal in CHANNELS:
        values = _usable_values(qc, signal, accepted_flags)
        for stage, mask in _stage_masks(qc.data):
            selected = values[mask & np.isfinite(values)]
            n = selected.size
            rows.append({
                "stage": stage,
                "signal": signal,
                "stage_minutes": mask.sum() / (60 * qc.grid_hz),
                "valid_minutes": n / (60 * qc.grid_hz),
                "coverage": n / mask.sum() if mask.any() else np.nan,
                "mean": selected.mean() if n else np.nan,
                "sd": selected.std(ddof=0) if n else np.nan,
                "iqr": np.diff(np.percentile(selected, [25, 75]))[0] if n else np.nan,
                "movement_intensity_g": (
                    np.maximum(selected - 1, 0).mean() if signal == "ACC" and n else np.nan
                ),
            })
    return pd.DataFrame(rows)


def plot_distributions(qc, *, kind="boxplot", accepted_flags=None, bins=40,
                       signals=("HR", "EDA", "TEMP", "ACC")):
    """Compare REM and NREM distributions. Returns a Matplotlib figure."""
    import matplotlib.pyplot as plt

    if kind not in {"boxplot", "histogram"}:
        raise ValueError("kind must be 'boxplot' or 'histogram'.")
    fig, axes = plt.subplots(len(signals), 1, figsize=(8, 2.6 * len(signals)),
                             squeeze=False, layout="constrained")
    for signal, ax in zip(signals, axes[:, 0]):
        values = _usable_values(qc, signal, accepted_flags)
        groups = {}
        for stage, mask in _stage_masks(qc.data):
            selected = values[mask & np.isfinite(values)]
            if stage != "all_sleep" and selected.size:
                groups[stage] = selected
        ax.set_title(f"{signal} ({UNITS[signal]})")
        if not groups:
            ax.text(0.5, 0.5, "No usable samples", ha="center", transform=ax.transAxes)
        elif kind == "boxplot":
            ax.boxplot(list(groups.values()), showfliers=False)
            ax.set_xticks(range(1, len(groups) + 1), labels=list(groups))
        else:
            edges = np.histogram_bin_edges(np.concatenate(list(groups.values())), bins=bins)
            for stage, selected in groups.items():
                weights = np.full(selected.size, 1 / selected.size)
                ax.hist(selected, bins=edges, weights=weights, alpha=0.5, label=stage)
            ax.set_ylabel("Fraction within stage")
            ax.legend()
    return fig


def plot_event(qc, event, *, context_s=10, signals=None):
    """Review a flag (one row of qc.flags) and nearby channels."""
    import matplotlib.pyplot as plt

    if signals is None:
        signals = {
            "HR": ("HR", "BVP", "ACC"),
            "EDA": ("EDA", "TEMP", "ACC"),
            "TEMP": ("TEMP", "EDA", "ACC"),
            "ACC": (*AXES, "ACC"),
            "BVP": ("BVP", "HR", "ACC"),
        }[event["signal"]]
    start, end = event["start_s"], event["end_s"]
    data = qc.data.loc[qc.data["TIMESTAMP"].between(start - context_s, end + context_s)]
    times = data["TIMESTAMP"].to_numpy()
    breaks = np.flatnonzero(np.diff(times) > 1.5 / qc.grid_hz) + 1
    fig, axes = plt.subplots(len(signals), 1, figsize=(10, 2 * len(signals)),
                             sharex=True, squeeze=False, layout="constrained")
    for signal, ax in zip(signals, axes[:, 0]):
        for chunk in np.split(np.arange(len(data)), breaks):
            ax.plot(times[chunk], data[signal].to_numpy()[chunk], color="C0",
                    marker="." if len(chunk) == 1 else None)
        ax.axvspan(start, end, color="C1", alpha=0.25)
        ax.set_ylabel(f"{signal} ({UNITS.get(signal, 'g')})")
    axes[-1, 0].set_xlabel("TIMESTAMP (s)")
    fig.suptitle(f"{event['signal']}: {event['reason']}")
    return fig
