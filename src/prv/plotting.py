"""Visualization helpers for BVP peak and PPI review."""

import json
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from src.prv.analysis import PeakDetectionResult
from src.prv.segments import BVPContinuousSegment
from src.visualization.plotting import visualization_downsample


def plot_bvp_peaks(
    segment: BVPContinuousSegment,
    detection: PeakDetectionResult,
    *,
    start_s: float | None = None,
    end_s: float | None = None,
    show_cleaned: bool = True,
    max_samples: int = 100_000,
) -> tuple[Any, Any]:
    """Plot raw BVP and detected peaks over a selected time interval."""
    import matplotlib.pyplot as plt

    start = segment.start_s if start_s is None else float(start_s)
    end = segment.end_s if end_s is None else float(end_s)
    if start >= end or start < segment.start_s or end > segment.end_s:
        raise ValueError("Plot bounds must be increasing and inside the BVP segment")
    if detection.segment_id != segment.segment_id:
        raise ValueError("Peak detection result belongs to a different segment")
    left = int(np.searchsorted(segment.timestamps, start, side="left"))
    right = int(np.searchsorted(segment.timestamps, end, side="left"))
    timestamps, values = visualization_downsample(
        segment.timestamps[left:right],
        segment.values[left:right],
        max_samples=max_samples,
    )
    rows = 2 if show_cleaned and detection.cleaned_values is not None else 1
    fig, axes = plt.subplots(rows, 1, figsize=(14, 5 + 2 * (rows - 1)), sharex=True)
    axes = np.atleast_1d(axes)
    axes[0].plot(timestamps, values, linewidth=0.7, label="Original BVP")
    peaks = detection.peak_table
    selected_peaks = peaks.loc[
        peaks["timestamp_s"].between(start, end, inclusive="left")
    ]
    if not selected_peaks.empty:
        axes[0].scatter(
            selected_peaks["timestamp_s"], selected_peaks["bvp_amplitude"],
            s=18, color="tab:red", marker="o", label="Detected peaks",
        )
    axes[0].set_ylabel("BVP (a.u.)")
    axes[0].legend(loc="upper right")
    if rows == 2:
        clean_times, clean_values = visualization_downsample(
            segment.timestamps[left:right],
            detection.cleaned_values[left:right],
            max_samples=max_samples,
        )
        axes[1].plot(clean_times, clean_values, linewidth=0.7, color="tab:orange",
                     label="NeuroKit2 cleaned BVP")
        axes[1].set_ylabel("Cleaned BVP")
        axes[1].legend(loc="upper right")
    axes[-1].set_xlabel("Original timestamp (seconds)")
    axes[-1].set_xlim(start, end)
    fig.suptitle(
        f"{segment.participant_id} | {segment.segment_id} | "
        f"{len(selected_peaks)} detected peaks"
    )
    fig.tight_layout()
    return fig, axes


def plot_ppi_qc_intervals(
    segment: BVPContinuousSegment,
    detection: PeakDetectionResult,
    ppi_table: pd.DataFrame,
    *,
    start_s: float | None = None,
    end_s: float | None = None,
) -> tuple[Any, Any]:
    """Plot waveform and PPI statuses/reasons for a bounded segment interval."""
    import matplotlib.pyplot as plt

    start = segment.start_s if start_s is None else float(start_s)
    end = segment.end_s if end_s is None else float(end_s)
    if start >= end or start < segment.start_s or end > segment.end_s:
        raise ValueError("Plot bounds must be increasing and inside the BVP segment")
    if detection.segment_id != segment.segment_id:
        raise ValueError("Peak detection result belongs to a different segment")
    ppis = ppi_table.loc[
        ppi_table["segment_id"].eq(segment.segment_id)
        & ppi_table["midpoint_s"].ge(start)
        & ppi_table["midpoint_s"].lt(end)
    ]
    left = int(np.searchsorted(segment.timestamps, start, side="left"))
    right = int(np.searchsorted(segment.timestamps, end, side="left"))
    fig, axes = plt.subplots(2, 1, figsize=(14, 7), sharex=True)
    times, values = visualization_downsample(
        segment.timestamps[left:right], segment.values[left:right]
    )
    axes[0].plot(times, values, linewidth=0.7, color="black", label="Original BVP")
    peaks = detection.peak_table.loc[
        detection.peak_table["timestamp_s"].ge(start)
        & detection.peak_table["timestamp_s"].lt(end)
    ]
    if not peaks.empty:
        axes[0].scatter(
            peaks["timestamp_s"], peaks["bvp_amplitude"],
            marker="o", s=18, color="tab:blue", label="Pulse peaks",
        )
    axes[0].set_ylabel("BVP (a.u.)")
    axes[0].legend(loc="upper right")

    colors = {"valid": "tab:green", "suspicious": "tab:orange", "invalid": "tab:red"}
    for status, rows in ppis.groupby("quality_status", sort=False):
        axes[1].scatter(
            rows["midpoint_s"], rows["ppi_ms"], s=20,
            color=colors.get(str(status), "tab:gray"), label=str(status),
        )
        for row in rows.itertuples(index=False):
            if getattr(row, "qc_reasons", ""):
                axes[1].annotate(
                    str(row.qc_reasons),
                    (row.midpoint_s, row.ppi_ms),
                    xytext=(3, 4), textcoords="offset points", fontsize=7,
                )
    axes[1].set_ylabel("PPI (ms)")
    axes[1].set_xlabel("Original timestamp (seconds)")
    axes[1].legend(loc="upper right")
    axes[1].set_xlim(start, end)
    fig.suptitle(f"{segment.participant_id} | {segment.segment_id} | PPI QC")
    fig.tight_layout()
    return fig, axes


def plot_saved_bvp_qc_intervals(
    recording: Any,
    saved_windows: pd.DataFrame,
    *,
    select: Sequence[int] | None = None,
    max_plots: int = 4,
    context_seconds: float = 15.0,
) -> list[tuple[Any, Any]]:
    """Reuse the project's QC interval plotter for saved final BVP QC windows."""
    from src.visualization.qc_explorer import plot_qc_intervals

    required = {
        "patient_id", "signal", "window_id", "start_s", "end_s",
        "signal_accepted", "qc_flag_counts",
    }
    missing = required.difference(saved_windows.columns)
    if missing:
        raise ValueError(f"Saved BVP QC windows are missing columns: {sorted(missing)}")
    rows = saved_windows.loc[
        saved_windows["signal"].astype(str).str.upper().eq("BVP")
    ].copy()
    if rows.empty:
        return []
    interval_rows = []
    for row in rows.itertuples(index=False):
        raw_flags = getattr(row, "qc_flag_counts")
        flags = json.loads(raw_flags) if isinstance(raw_flags, str) else raw_flags
        failed = sorted(
            str(name) for name, count in (flags or {}).items()
            if count is not None and float(count) > 0
        )
        accepted = _bool_value(getattr(row, "signal_accepted"))
        if accepted and not failed:
            continue
        interval_rows.append({
            "patient_id": str(row.patient_id),
            "interval_id": str(row.window_id),
            "start_s": float(row.start_s),
            "end_s": float(row.end_s),
            "duration_s": float(row.end_s) - float(row.start_s),
            "window_ids": [row.window_id],
            "signals": ["BVP"],
            "failed_checks": failed,
            "qc_status": "warning" if accepted else "rejected",
            "rejection_reasons": getattr(row, "rejection_reasons", ""),
            "stage_composition": getattr(row, "stage_composition", {}),
            "check_details": [],
        })
    if not interval_rows:
        return []
    return plot_qc_intervals(
        pd.DataFrame(interval_rows),
        select=select,
        max_plots=max_plots,
        recording=recording,
        signals=["BVP"],
        context_before_seconds=context_seconds,
        context_after_seconds=context_seconds,
        show_qc_flags=False,
        show_apnea_events=False,
    )


def _bool_value(value: object) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, str) and value.strip().lower() in {"true", "false"}:
        return value.strip().lower() == "true"
    if value in (0, 1):
        return bool(value)
    raise ValueError(f"Expected a saved boolean QC value, got {value!r}")
