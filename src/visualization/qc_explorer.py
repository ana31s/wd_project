"""Collect and visualize existing DREAMT quality-control results."""

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from src.models.psg_labels import EventAnnotation, PSGLabels
from src.models.signals import BaseSignal
from src.processing.windows import AnalysisWindow
from src.quality.results import QCInterval, QCStatus, QualityReport
from src.visualization.plotting import PSG_COLORS, validate_stages, visualization_downsample


def _period(signal: BaseSignal) -> float:
    rate = signal.storage_sampling_rate or signal.original_sampling_rate
    if rate is not None:
        return 1.0 / float(rate)
    if len(signal.timestamps) > 1:
        return float(np.median(np.diff(signal.timestamps)))
    return 0.0


def _mask_intervals(
    signal: BaseSignal,
    mask: np.ndarray,
    *,
    check_name: str,
) -> list[QCInterval]:
    if mask is None or len(mask) != signal.n_samples:
        return []
    indices = np.flatnonzero(np.asarray(mask, dtype=bool))
    if not len(indices):
        return []
    period = _period(signal)
    intervals = []
    run_start = previous = int(indices[0])
    for index_value in indices[1:]:
        index = int(index_value)
        gap = signal.timestamps[index] - signal.timestamps[previous]
        if index != previous + 1 or (period and gap > 1.5 * period):
            intervals.append(QCInterval(
                float(signal.timestamps[run_start]),
                float(signal.timestamps[previous] + period),
                f"{check_name}_flagged_mask",
                run_start,
                previous + 1,
            ))
            run_start = index
        previous = index
    intervals.append(QCInterval(
        float(signal.timestamps[run_start]),
        float(signal.timestamps[previous] + period),
        f"{check_name}_flagged_mask",
        run_start,
        previous + 1,
    ))
    return intervals


def _window_stage_selected(window: AnalysisWindow, stages: Sequence[str]) -> bool:
    selected = set(stages)
    stage = window.stage
    if stage is not None:
        if stage in {"P", "Missing"} and stage not in selected:
            return False
        if stage not in {"Mixed"} and stage not in selected:
            return False
    composition = window.stage_coverage
    if composition:
        if any(stage_name in {"P", "Missing"} and fraction > 0
               for stage_name, fraction in composition.items()
               if stage_name not in selected):
            return False
        if any(stage_name not in selected and fraction > 0
               for stage_name, fraction in composition.items()):
            return False
    return True


def _window_check_details(
    window: AnalysisWindow,
    qc_reports: Mapping[str, QualityReport],
) -> tuple[list[dict[str, Any]], int, float | None]:
    details = []
    unique_flags: set[tuple[str, int]] = set()
    for signal_name, signal_window in window.signals.items():
        report = qc_reports.get(signal_name)
        if report is None:
            continue
        source = signal_window.segments[0].source if signal_window.segments else None
        if source is None:
            continue
        for result in report.results:
            if result.status is QCStatus.PASSED or result.status is QCStatus.SKIPPED:
                continue
            overlap_mask = np.zeros(source.n_samples, dtype=bool)
            for interval in result.flagged_intervals:
                if interval.start is not None:
                    overlap_mask |= (
                        source.timestamps >= max(window.start, interval.start)
                    ) & (source.timestamps < min(window.end, interval.end)
                           if interval.end is not None else source.timestamps >= window.start)
            if result.flagged_mask is not None:
                overlap_mask |= result.flagged_mask & (
                    (source.timestamps >= window.start) & (source.timestamps < window.end)
                )
            indices = np.flatnonzero(overlap_mask)
            if len(indices):
                unique_flags.update((signal_name, int(index)) for index in indices)
            if len(indices) or result.flagged_intervals:
                details.append({
                    "signal": signal_name,
                    "check": result.check_name,
                    "category": result.category,
                    "status": result.status.value,
                    "n_flagged_samples": int(len(indices)),
                    "parameters": dict(result.parameters),
                    "metrics": dict(result.metrics),
                    "intervals": [
                        {
                            "start": item.start,
                            "end": item.end,
                            "reason": item.reason,
                            "start_index": item.start_index,
                            "end_index": item.end_index,
                        }
                        for item in result.flagged_intervals
                    ],
                })
    n_flagged = len(unique_flags)
    fraction = n_flagged / sum(
        signal_window.observed_sample_count
        for signal_window in window.signals.values()
    ) if sum(signal_window.observed_sample_count for signal_window in window.signals.values()) else None
    return details, n_flagged, fraction


def collect_qc_windows(
    windows: Iterable[AnalysisWindow],
    qc_reports: Mapping[str, QualityReport],
    *,
    stages: Iterable[str] | None = None,
    merge_overlaps: bool = True,
    merge_adjacent: bool = True,
    merge_gap_seconds: float = 0.0,
) -> pd.DataFrame:
    """Collect negative QC findings and rejected windows at window granularity."""
    if merge_gap_seconds < 0:
        raise ValueError("merge_gap_seconds must be nonnegative")
    selected = validate_stages(stages)
    rows = []
    for index, window in enumerate(windows):
        if not _window_stage_selected(window, selected):
            continue
        check_details, n_flagged, fraction = _window_check_details(window, qc_reports)
        signal_rejections = []
        rejection_reasons = []
        for signal_name, signal_window in window.signals.items():
            if signal_window.rejection_reason:
                signal_rejections.append(signal_name)
                rejection_reasons.append(signal_window.rejection_reason)
        rejected = window.stage_status == "rejected" or signal_rejections or not window.accepted
        if not check_details and not rejected:
            continue
        failed_checks = sorted({
            detail["check"] for detail in check_details
            if detail["status"] == "failed"
        })
        qc_status = "warning" if check_details and not rejected else "rejected"
        if check_details and rejected:
            qc_status = "warning_and_rejected"
        rows.append({
            "patient_id": window.patient_id,
            "interval_id": None,
            "start_s": float(window.start),
            "end_s": float(window.end),
            "duration_s": float(window.duration_seconds),
            "window_ids": [index],
            "signals": sorted(window.signals),
            "failed_checks": failed_checks,
            "qc_status": qc_status,
            "n_flagged_samples": n_flagged,
            "flagged_fraction": fraction,
            "stage_composition": dict(window.stage_coverage),
            "rejection_reasons": sorted(set(rejection_reasons)),
            "check_details": check_details,
            "original_qc_intervals": [
                interval
                for detail in check_details
                for interval in detail["intervals"]
            ],
        })
    collected = pd.DataFrame(rows)
    if collected.empty:
        return pd.DataFrame(columns=[
            "patient_id", "interval_id", "start_s", "end_s", "duration_s",
            "window_ids", "signals", "failed_checks", "qc_status",
            "n_flagged_samples", "flagged_fraction", "stage_composition",
            "rejection_reasons", "check_details", "original_qc_intervals",
        ])
    result = merge_qc_intervals(
        collected,
        merge_overlaps=merge_overlaps,
        merge_adjacent=merge_adjacent,
        merge_gap_seconds=merge_gap_seconds,
    )
    for interval_id, index in enumerate(result.index, start=1):
        result.at[index, "interval_id"] = f"qc-{interval_id}"
    return result


def collect_qc_intervals(
    windows: Iterable[AnalysisWindow],
    qc_reports: Mapping[str, QualityReport],
    *,
    stages: Iterable[str] | None = None,
    merge_overlaps: bool = True,
    merge_adjacent: bool = True,
    merge_gap_seconds: float = 0.0,
) -> pd.DataFrame:
    """Collect actual QC-interval and flagged-sample granularity from existing reports."""
    selected = validate_stages(stages)
    if merge_gap_seconds < 0:
        raise ValueError("merge_gap_seconds must be nonnegative")
    rows = []
    for window_index, window in enumerate(windows):
        if not _window_stage_selected(window, selected):
            continue
        for signal_name, signal_window in window.signals.items():
            report = qc_reports.get(signal_name)
            if report is None:
                continue
            source = signal_window.segments[0].source if signal_window.segments else None
            if source is None:
                continue
            for result in report.results:
                intervals = list(result.flagged_intervals)
                if result.flagged_mask is not None:
                    intervals.extend(_mask_intervals(source, result.flagged_mask,
                                                     check_name=result.check_name))
                for interval in intervals:
                    if interval.start is None or interval.end is None:
                        continue
                    start = max(float(interval.start), float(window.start))
                    end = min(float(interval.end), float(window.end))
                    if end <= start:
                        continue
                    rows.append({
                        "patient_id": window.patient_id,
                        "interval_id": None,
                        "start_s": start,
                        "end_s": end,
                        "duration_s": end - start,
                        "window_ids": [window_index],
                        "signals": [signal_name],
                        "failed_checks": [result.check_name],
                        "qc_status": "warning" if result.category == "suspicious" else "excluded",
                        "n_flagged_samples": 1,
                        "flagged_fraction": None,
                        "stage_composition": dict(window.stage_coverage),
                        "rejection_reasons": (
                            [window.rejection_reason] if window.rejection_reason else []
                        ),
                        "check_details": [{
                            "signal": signal_name,
                            "check": result.check_name,
                            "category": result.category,
                            "status": result.status.value,
                            "parameters": dict(result.parameters),
                            "metrics": dict(result.metrics),
                        }],
                        "original_qc_intervals": [interval],
                    })
        if not window.accepted:
            rows.append({
                "patient_id": window.patient_id,
                "interval_id": None,
                "start_s": float(window.start),
                "end_s": float(window.end),
                "duration_s": float(window.duration_seconds),
                "window_ids": [window_index],
                "signals": sorted(window.signals),
                "failed_checks": [],
                "qc_status": "rejected",
                "n_flagged_samples": 0,
                "flagged_fraction": None,
                "stage_composition": dict(window.stage_coverage),
                "rejection_reasons": (
                    [window.rejection_reason] if window.rejection_reason else []
                ),
                "check_details": [],
                "original_qc_intervals": [],
            })
    collected = pd.DataFrame(rows)
    if collected.empty:
        return pd.DataFrame(columns=[
            "patient_id", "interval_id", "start_s", "end_s", "duration_s",
            "window_ids", "signals", "failed_checks", "qc_status",
            "n_flagged_samples", "flagged_fraction", "stage_composition",
            "rejection_reasons", "check_details", "original_qc_intervals",
        ])
    result = merge_qc_intervals(
        collected,
        merge_overlaps=merge_overlaps,
        merge_adjacent=merge_adjacent,
        merge_gap_seconds=merge_gap_seconds,
    )
    for interval_id, index in enumerate(result.index, start=1):
        result.at[index, "interval_id"] = f"qc-{interval_id}"
    return result


def merge_qc_intervals(
    intervals: pd.DataFrame,
    *,
    merge_overlaps: bool = True,
    merge_adjacent: bool = True,
    merge_gap_seconds: float = 0.0,
) -> pd.DataFrame:
    """Merge interval rows using timestamps, preserving provenance lists."""
    if merge_gap_seconds < 0:
        raise ValueError("merge_gap_seconds must be nonnegative")
    if intervals.empty:
        return intervals.copy()
    if not merge_overlaps and not merge_adjacent and merge_gap_seconds == 0:
        result = intervals.copy()
        result = result.reset_index(drop=True)
        return result
    ordered = intervals.sort_values(["start_s", "end_s"]).reset_index(drop=True)
    merged = []
    for _, row in ordered.iterrows():
        if not merged:
            merged.append(dict(row))
            continue
        current = merged[-1]
        gap = float(row["start_s"]) - float(current["end_s"])
        overlap = gap <= 0
        adjacent = merge_adjacent and gap >= 0 and gap <= merge_gap_seconds
        if merge_overlaps and overlap:
            should_merge = True
        elif adjacent:
            should_merge = True
        else:
            should_merge = False
        if should_merge:
            current["end_s"] = max(float(current["end_s"]), float(row["end_s"]))
            current["duration_s"] = current["end_s"] - current["start_s"]
            for field in ("window_ids", "signals", "failed_checks", "rejection_reasons"):
                current[field] = list(dict.fromkeys(
                    [*current.get(field, []), *row.get(field, [])]
                ))
            if overlap:
                current["n_flagged_samples"] = max(
                    int(current.get("n_flagged_samples", 0) or 0),
                    int(row.get("n_flagged_samples", 0) or 0),
                )
            else:
                current["n_flagged_samples"] = int(
                    current.get("n_flagged_samples", 0) or 0
                ) + int(row.get("n_flagged_samples", 0) or 0)
            current["check_details"] = [
                *current.get("check_details", []),
                *row.get("check_details", []),
            ]
            current["original_qc_intervals"] = [
                *current.get("original_qc_intervals", []),
                *row.get("original_qc_intervals", []),
            ]
            composition = current.get("stage_composition", {})
            for stage, fraction in row.get("stage_composition", {}).items():
                composition[stage] = max(float(composition.get(stage, 0.0)), float(fraction))
            current["stage_composition"] = composition
            statuses = {current["qc_status"], row["qc_status"]}
            if "warning_and_rejected" in statuses or (
                "warning" in statuses and "rejected" in statuses
            ):
                current["qc_status"] = "warning_and_rejected"
            elif "rejected" in statuses:
                current["qc_status"] = "rejected"
        else:
            merged.append(dict(row))
    return pd.DataFrame(merged).reset_index(drop=True)


def summarize_qc_intervals(intervals: pd.DataFrame) -> pd.DataFrame:
    """Summarize counts and durations without interpreting QC findings."""
    if intervals.empty:
        return pd.DataFrame(columns=[
            "signal", "check", "count", "total_duration_s", "n_flagged_samples",
        ])
    rows = []
    for signal in sorted(set(
        signal for signals in intervals["signals"].dropna()
        for signal in signals
    ) if "signals" in intervals else set()):
        checks = sorted({
            detail["check"]
            for details in intervals["check_details"].fillna("")
            for detail in (details if isinstance(details, list) else [])
            if detail.get("signal") == signal
        })
        for check in checks:
            matching = intervals[
                intervals["check_details"].apply(
                    lambda details: any(
                        isinstance(detail, dict)
                        and detail.get("signal") == signal
                        and detail.get("check") == check
                        for detail in (details if isinstance(details, list) else [])
                    )
                )
            ]
            rows.append({
                "signal": signal,
                "check": check,
                "count": len(matching),
                "total_duration_s": float(matching["duration_s"].sum()),
                "n_flagged_samples": int(matching["n_flagged_samples"].sum()),
            })
    return pd.DataFrame(rows)


def summarize_qc_coverage(
    windows: Iterable[AnalysisWindow],
    qc_reports: Mapping[str, QualityReport] | None = None,
) -> pd.DataFrame:
    """Summarize source, QC-valid, and accepted coverage by patient/signal/stage."""
    rows = []
    reports = qc_reports or {}
    for window in windows:
        stage = window.stage or "Missing"
        for signal_name, signal_window in window.signals.items():
            report = reports.get(signal_name)
            qc_valid_recording_rows = None
            if report is not None:
                combined = report.combined_validity_mask()
                qc_valid_recording_rows = (
                    int(np.count_nonzero(combined))
                    if combined is not None else None
                )
            rows.append({
                "patient_id": window.patient_id,
                "signal": signal_name,
                "stage": stage,
                "available_source_rows": signal_window.observed_sample_count,
                "qc_valid_rows": signal_window.valid_sample_count,
                "valid_grid_fraction":
                    signal_window.grid_row_coverage_percentage / 100.0,
                "independent_observation_count":
                    signal_window.independent_observation_count,
                "valid_independent_observation_count":
                    signal_window.valid_independent_observation_count,
                "window_accepted": bool(signal_window.accepted),
                "qc_valid_recording_rows_if_available": qc_valid_recording_rows,
            })
    if not rows:
        return pd.DataFrame(columns=[
            "patient_id", "signal", "stage", "available_source_rows",
            "qc_valid_rows", "valid_grid_fraction",
            "independent_observation_count",
            "valid_independent_observation_count", "window_accepted",
        ])
    frame = pd.DataFrame(rows)
    return frame.groupby(
        ["patient_id", "signal", "stage"], dropna=False, sort=True
    ).agg(
        available_source_rows=("available_source_rows", "sum"),
        qc_valid_rows=("qc_valid_rows", "sum"),
        valid_grid_fraction=("valid_grid_fraction", "mean"),
        independent_observation_count=("independent_observation_count", "sum"),
        valid_independent_observation_count=(
            "valid_independent_observation_count", "sum"
        ),
        window_count=("window_accepted", "size"),
        accepted_window_count=("window_accepted", "sum"),
        window_acceptance_rate=("window_accepted", "mean"),
    ).reset_index()


def plot_qc_interval(
    interval: Mapping[str, Any] | pd.Series,
    *,
    recording: Any = None,
    raw_signals: Mapping[str, BaseSignal] | None = None,
    psg_labels: PSGLabels | None = None,
    respiratory_events: Mapping[str, EventAnnotation] | None = None,
    qc_reports: Mapping[str, QualityReport] | None = None,
    context_before_seconds: float = 30.0,
    context_after_seconds: float = 30.0,
    signals: Iterable[str] | None = None,
    show_qc_flags: bool = True,
    show_psg_stages: bool = True,
    show_apnea_events: bool = True,
    show_window_boundaries: bool = True,
    show_excluded_samples: bool = True,
    figsize: tuple[float, float] = (14, 8),
    max_samples: int = 100_000,
) -> tuple[Any, Any]:
    """Plot one collected interval with lazy channel loading when recording is provided."""
    if context_before_seconds < 0 or context_after_seconds < 0:
        raise ValueError("Context durations must be nonnegative")
    import matplotlib.pyplot as plt

    start = float(interval["start_s"]) - context_before_seconds
    end = float(interval["end_s"]) + context_after_seconds
    selected = (
        tuple(signals)
        if signals is not None
        else tuple(interval.get("signals", ()) or ())
    )
    if not selected:
        raise ValueError("No signals were selected for plotting")
    if raw_signals is None:
        if recording is None:
            raise ValueError("Provide raw_signals or a recording")
        raw_signals = recording.get_signals(selected, interval=(start, end))
    if psg_labels is None and recording is not None:
        psg_labels = recording.psg_labels
    if respiratory_events is None and recording is not None and show_apnea_events:
        respiratory_events = recording.respiratory_events

    count = len(selected) + (1 if show_psg_stages else 0)
    fig, axes = plt.subplots(count, 1, figsize=figsize, sharex=True, squeeze=False)
    axes = axes[:, 0]
    for axis, name in zip(axes[:len(selected)], selected):
        signal = raw_signals[name]
        left = int(np.searchsorted(signal.timestamps, start, side="left"))
        right = int(np.searchsorted(signal.timestamps, end, side="left"))
        timestamps = signal.timestamps[left:right]
        values = np.asarray(signal.values[left:right])
        if values.ndim == 2:
            axis.plot(timestamps, np.sqrt(np.sum(values ** 2, axis=1)),
                      linewidth=0.7, label=f"{name} magnitude")
        else:
            timestamps, values = visualization_downsample(
                timestamps, values, max_samples=max_samples,
            )
            axis.plot(timestamps, values, linewidth=0.7, label=f"{name} raw")
        if show_qc_flags and qc_reports is not None:
            report = qc_reports.get(name)
            if report is not None:
                for result in report.results:
                    if result.status is QCStatus.SKIPPED or result.flagged_mask is None:
                        continue
                    flags = result.flagged_mask
                    if len(flags) != signal.n_samples:
                        continue
                    flag_indices = np.flatnonzero(
                        flags & (signal.timestamps >= start)
                        & (signal.timestamps < end)
                    )
                    if len(flag_indices):
                        flag_values = np.asarray(signal.values[flag_indices])
                        if flag_values.ndim == 2:
                            flag_values = np.sqrt(np.sum(flag_values ** 2, axis=1))
                        axis.scatter(
                            signal.timestamps[flag_indices],
                            flag_values,
                            s=12,
                            marker="x",
                            label=f"{result.check_name} warning",
                        )
                    if show_excluded_samples and name in interval.get("failed_checks", []):
                        pass
        for interval_start, interval_end in [
            (interval["start_s"], interval["end_s"]),
        ]:
            axis.axvspan(interval_start, interval_end, color="#d62728",
                         alpha=0.12, label="collected interval")
        axis.set_ylabel(name)
        axis.legend(loc="upper right", fontsize="small")

    if show_psg_stages and psg_labels is not None:
        stage_axis = axes[-1]
        stage_intervals = psg_labels.get_stages(start, end)
        stage_names = list(dict.fromkeys(item.stage for item in stage_intervals))
        for row, stage in enumerate(stage_names):
            stage_axis.broken_barh(
                [(item.start, item.end - item.start)
                 for item in stage_intervals if item.stage == stage],
                (row - 0.35, 0.7),
                facecolors=PSG_COLORS.get(stage, "#cccccc"),
            )
        stage_axis.set_yticks(range(len(stage_names)), stage_names)
        stage_axis.set_ylabel("PSG")
    elif show_psg_stages:
        axes[-1].text(0.5, 0.5, "PSG annotations unavailable",
                      ha="center", va="center", transform=axes[-1].transAxes)

    if respiratory_events and show_apnea_events:
        event_axis = axes[len(selected)] if show_psg_stages else axes[-1]
        for name, event in respiratory_events.items():
            mask = event.values == 1
            indices = np.flatnonzero(
                mask & (event.timestamps >= start) & (event.timestamps < end)
            )
            if len(indices):
                event_axis.scatter(
                    event.timestamps[indices],
                    np.full(len(indices), 1),
                    marker="|",
                    s=60,
                    label=name,
                )
        event_axis.legend(loc="upper right", fontsize="small")

    for axis in axes:
        axis.set_xlim(start, end)
        if show_window_boundaries:
            axis.axvline(interval["start_s"], color="#555555", linestyle="--", linewidth=1)
            axis.axvline(interval["end_s"], color="#555555", linestyle="--", linewidth=1)
    axes[-1].set_xlabel("Original timestamp (seconds)")
    fig.tight_layout()
    return fig, axes


def plot_qc_intervals(
    intervals: pd.DataFrame,
    *,
    select: Sequence[int] | None = None,
    max_plots: int = 8,
    **kwargs: Any,
) -> list[tuple[Any, Any]]:
    """Plot a bounded selection of collected intervals; never calls plt.show()."""
    if intervals.empty:
        return []
    if max_plots < 1:
        raise ValueError("max_plots must be at least 1")
    indices = list(select) if select is not None else list(range(min(max_plots, len(intervals))))
    figures = []
    for row_index in indices[:max_plots]:
        if row_index < 0 or row_index >= len(intervals):
            raise IndexError("Selected interval row index is out of bounds")
        figures.append(plot_qc_interval(intervals.iloc[row_index], **kwargs))
    return figures
