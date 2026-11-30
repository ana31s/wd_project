import numpy as np
import pandas as pd

from src.processing.windows import AnalysisWindow, SignalWindow, WindowDataSegment
from src.quality.results import QCInterval, QCStatus, QualityCheckResult, QualityReport
from src.models.signals import HRSignal
from src.visualization.qc_explorer import (
    collect_qc_intervals,
    collect_qc_windows,
    merge_qc_intervals,
    plot_qc_intervals,
)


def make_window(start, end, *, stage="N2", accepted=True, reason=None,
                signal=None, failed_check="flatline"):
    signal = signal or HRSignal(
        np.arange(start, end, dtype=float),
        np.full(int(end - start), 60.0),
        storage_sampling_rate=1,
    )
    segment = WindowDataSegment(
        signal,
        np.ones(signal.n_samples, dtype=bool),
        0,
        signal.n_samples,
    )
    signal_window = SignalWindow(
        signal_name="HR",
        signal_id="hr",
        segments=(segment,),
        observed_sample_count=signal.n_samples,
        valid_sample_count=signal.n_samples,
        expected_grid_sample_count=signal.n_samples,
        valid_sample_percentage=100,
        grid_row_coverage_percentage=100,
        independent_observation_count=signal.n_samples,
        valid_independent_observation_count=signal.n_samples,
        independent_observation_percentage=100,
        status="accepted" if accepted else "rejected",
        accepted=accepted,
        incomplete=False,
        rejection_reason=reason,
    )
    return AnalysisWindow(
        start=float(start),
        end=float(end),
        patient_id="p1",
        recording_id="night",
        stage=stage,
        stage_coverage={stage: 1.0},
        stage_status="assigned" if accepted else "rejected",
        stage_rejection_reason=reason if not accepted else None,
        signals={"HR": signal_window},
    )


def make_report(signal, failed=True):
    mask = np.zeros(signal.n_samples, dtype=bool)
    intervals = ()
    if failed:
        mask[1] = True
        intervals = (QCInterval(float(signal.timestamps[1]), float(signal.timestamps[2]),
                                "low_variation_window", 1, 2),)
    result = QualityCheckResult(
        signal_name="HR",
        check_name="flatline",
        category="suspicious",
        status=QCStatus.FAILED if failed else QCStatus.PASSED,
        sample_count=signal.n_samples,
        evaluated_samples=signal.n_samples,
        flagged_mask=mask,
        validity_mask=~mask,
        flagged_intervals=intervals,
    )
    return QualityReport(
        signal_name="HR",
        signal_id="hr",
        sample_count=signal.n_samples,
        results=(result,),
        exclusionary_checks=frozenset({"missing_values"}),
    )


def test_accepted_window_with_warning_is_collected_and_clean_window_is_not():
    signal = HRSignal([0, 1, 2, 3], [60, 60, 60, 60], storage_sampling_rate=1)
    warning_window = make_window(0, 4, signal=signal)
    clean_window = make_window(4, 8, signal=HRSignal(
        [4, 5, 6, 7], [60, 60, 60, 60], storage_sampling_rate=1
    ))
    report = make_report(signal)
    clean_report = make_report(clean_window.signals["HR"].segments[0].source, failed=False)

    result = collect_qc_windows(
        [warning_window, clean_window],
        {"HR": report},
        stages=["N2"],
    )
    assert len(result) == 1
    assert result.iloc[0]["qc_status"] in {"warning", "warning_and_rejected"}
    assert result.iloc[0]["failed_checks"] == ["flatline"]


def test_rejected_window_is_collected_even_without_qc_warning():
    window = make_window(0, 2, accepted=False, reason="insufficient_psg_coverage")
    result = collect_qc_windows([window], {}, stages=["N2"])
    assert len(result) == 1
    assert result.iloc[0]["qc_status"] == "rejected"
    assert result.iloc[0]["rejection_reasons"] == ["insufficient_psg_coverage"]


def test_overlap_and_adjacent_merging_preserve_provenance():
    frame = pd.DataFrame([
        {"start_s": 0, "end_s": 5, "duration_s": 5, "window_ids": [1],
         "signals": ["HR"], "failed_checks": ["flatline"], "n_flagged_samples": 2,
         "rejection_reasons": [], "qc_status": "warning",
         "stage_composition": {"N2": 1.0}, "check_details": [{"check": "flatline"}],
         "original_qc_intervals": [{"start": 1, "end": 3}]},
        {"start_s": 4, "end_s": 8, "duration_s": 4, "window_ids": [2],
         "signals": ["EDA"], "failed_checks": ["abrupt_change"], "n_flagged_samples": 1,
         "rejection_reasons": ["coverage"], "qc_status": "warning_and_rejected",
         "stage_composition": {"N2": 1.0}, "check_details": [{"check": "abrupt_change"}],
         "original_qc_intervals": [{"start": 5, "end": 7}]},
    ])
    merged = merge_qc_intervals(frame)
    assert len(merged) == 1
    assert merged.iloc[0]["start_s"] == 0
    assert merged.iloc[0]["end_s"] == 8
    assert set(merged.iloc[0]["signals"]) == {"HR", "EDA"}
    assert set(merged.iloc[0]["failed_checks"]) == {"flatline", "abrupt_change"}


def test_p_missing_filtered_and_empty_plot_selection_is_safe():
    p_window = make_window(0, 2, stage="P")
    missing_window = make_window(2, 4, stage="Missing")
    n_window = make_window(
        4, 6, stage="N2", accepted=False,
        reason="insufficient_valid_coverage",
    )
    result = collect_qc_windows([p_window, missing_window, n_window], {}, stages=["N2"])
    assert len(result) == 1

    empty = pd.DataFrame()
    assert plot_qc_intervals(empty) == []


def test_event_intervals_use_report_mask_and_intervals():
    signal = HRSignal([0, 1, 2, 3], [60, 60, 60, 60], storage_sampling_rate=1)
    window = make_window(0, 4, signal=signal)
    report = make_report(signal)
    result = collect_qc_intervals([window], {"HR": report}, stages=["N2"])
    assert not result.empty
    assert set(result["failed_checks"].explode()) == {"flatline"}
