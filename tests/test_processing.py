import numpy as np
import pandas as pd
import pytest
import csv

from src.config import PreprocessingConfig, PSGConfig, QualityConfig, WindowConfig
from src.io.patient_repository import PatientRepository
from src.models.psg_labels import PSGLabels, StageInterval
from src.models.signals import BVPSignal, EDASignal, HRSignal
from src.processing import (
    ProcessedSignal, SignalPreprocessor, WindowGenerator, windows_to_dataframe,
)
from src.quality import AbruptChangeCheck, MissingValueCheck, QualityController


def test_preprocessed_64hz_source_keeps_wake_and_preserves_timestamps(tmp_path):
    from scripts.preprocess_64hz import preprocess_file

    source = tmp_path / "source.csv"
    destination = tmp_path / "preprocessed.csv"
    with source.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["TIMESTAMP", "Sleep_Stage", "BVP"])
        writer.writerow(["12.123456789", "P", "1"])
        writer.writerow(["12.139081789", "W", "2"])
        writer.writerow(["12.154706789", "Missing", "3"])
        writer.writerow(["12.170331789", "R", "4"])

    counts = preprocess_file(source, destination)
    frame = pd.read_csv(destination)

    assert counts["kept_rows"] == 2
    assert counts["excluded_rows"] == 2
    assert frame["Sleep_Stage"].tolist() == ["W", "R"]
    assert frame["TIMESTAMP"].tolist() == [12.139081789, 12.170331789]


def test_preprocessing_masks_without_mutating_or_realigning_source():
    signal = EDASignal(
        [10, 10.25, 10.5, 10.75], [1.0, 2.0, np.nan, np.inf],
        signal_id="synthetic:EDA",
    )
    values_before = signal.values.copy()
    timestamps_before = signal.timestamps.copy()
    result = SignalPreprocessor(PreprocessingConfig(
        start_seconds=10.25,
        end_seconds=10.75,
    )).process(signal, qc_mask=np.array([True, False, True, True]))

    assert isinstance(result, ProcessedSignal)
    assert result.source is signal
    assert result.n_samples == signal.n_samples
    np.testing.assert_array_equal(result.timestamps, timestamps_before)
    assert not result.values.flags.writeable
    np.testing.assert_array_equal(result.original_missing_mask, [False, False, True, False])
    np.testing.assert_array_equal(result.original_invalid_mask, [False, False, True, True])
    np.testing.assert_array_equal(result.qc_validity_mask, [True, False, True, True])
    np.testing.assert_array_equal(result.interval_mask, [False, True, True, False])
    np.testing.assert_array_equal(result.validity_mask, [False, False, False, False])
    assert np.isnan(result.masked_values()[1:3]).all()
    np.testing.assert_array_equal(signal.values, values_before)
    np.testing.assert_array_equal(signal.timestamps, timestamps_before)
    assert result.processing_history[-1].startswith("interval_selection")


def test_preprocessor_uses_only_exclusionary_qc_checks():
    signal = HRSignal([0, 1, 2, 3, 4], [60, np.nan, 61, 100, 100],
                      storage_sampling_rate=1)
    controller = QualityController(
        [MissingValueCheck(), AbruptChangeCheck()],
        config=QualityConfig(
            enabled_checks=frozenset({"missing_values", "abrupt_change"}),
            exclusionary_checks=frozenset({"missing_values"}),
            check_parameters={
                "abrupt_change": {"HR": {"absolute_threshold": 20}},
            },
        ),
    )
    report = controller.run(signal)
    assert report.results[1].flagged_mask.tolist() == [False, False, False, True, False]

    processed = SignalPreprocessor(PreprocessingConfig(
        exclusionary_checks=frozenset({"missing_values"}),
    )).process(signal, qc_report=report)
    assert processed.validity_mask.tolist() == [True, False, True, True, True]
    np.testing.assert_array_equal(signal.values, [60, np.nan, 61, 100, 100])


def test_preprocessing_stage_selection_keeps_timestamp_gaps_separate():
    timestamps = np.arange(8, dtype=float)
    stages = ["N1", "N1", "W", "W", "R", "R", "W", "N1"]
    labels = PSGLabels(timestamps, stages, storage_sampling_rate=1)
    signal = HRSignal(timestamps, np.arange(8), storage_sampling_rate=1)
    processed = SignalPreprocessor(PreprocessingConfig(
        selected_stages=frozenset({"N1", "R"}),
    )).process(signal, psg_labels=labels)

    np.testing.assert_array_equal(processed.timestamps, timestamps)
    np.testing.assert_array_equal(
        processed.selection_mask, [True, True, False, False, True, True, False, True]
    )
    window = WindowGenerator(WindowConfig(duration_seconds=8)).generate(processed)[0]
    segments = window.signals["HR"].segments
    assert [segment.timestamps.tolist() for segment in segments] == [
        [0.0, 1.0], [4.0, 5.0], [7.0],
    ]
    assert not segments[0].values.flags.writeable


def test_nonzero_window_boundaries_and_overlap_modes():
    signal = HRSignal(np.arange(100, 110), np.arange(10), storage_sampling_rate=1)
    disjoint = WindowGenerator(WindowConfig(duration_seconds=5)).generate(signal)
    assert [(window.start, window.end) for window in disjoint] == [
        (100, 105), (105, 110),
    ]

    overlapping = WindowGenerator(WindowConfig(
        duration_seconds=4, overlap_seconds=2,
    )).generate(signal)
    assert [(window.start, window.end) for window in overlapping] == [
        (100, 104), (102, 106), (104, 108), (106, 110), (108, 110),
    ]
    assert overlapping[-1].signals["HR"].status == "rejected"


def _stage_labels():
    return PSGLabels.from_intervals([
        StageInterval(10, 22, "N2"),
        StageInterval(22, 30, "R"),
    ])


def test_window_stage_assignment_policies_use_time_coverage():
    signal = HRSignal(np.arange(10, 30), np.ones(20), storage_sampling_rate=1)
    labels = _stage_labels()

    single = WindowGenerator(WindowConfig(
        duration_seconds=20, start_seconds=10, end_seconds=30,
        stage_assignment_policy="single_stage",
    )).generate(signal, psg_labels=labels)[0]
    assert single.stage is None
    assert single.stage_rejection_reason == "multiple_stages_in_window"

    majority = WindowGenerator(WindowConfig(
        duration_seconds=20, start_seconds=10, end_seconds=30,
        stage_assignment_policy="majority_stage",
        minimum_majority_coverage=0.6,
    )).generate(signal, psg_labels=labels)[0]
    assert majority.stage == "N2"
    assert majority.stage_coverage == {"N2": 0.6, "R": 0.4}

    mixed = WindowGenerator(WindowConfig(
        duration_seconds=20, start_seconds=10, end_seconds=30,
        stage_assignment_policy="mixed_stage",
    )).generate(signal, psg_labels=labels)[0]
    assert mixed.stage == "Mixed"
    assert mixed.stage_coverage == {"N2": 0.6, "R": 0.4}


def test_window_stage_filter_is_configurable_and_does_not_exclude_preparation():
    signal = HRSignal(np.arange(4), np.ones(4), storage_sampling_rate=1)
    labels = PSGLabels.from_intervals([
        StageInterval(0, 2, "P"),
        StageInterval(2, 4, "N2"),
    ])
    window = WindowGenerator(WindowConfig(
        duration_seconds=2, start_seconds=0, end_seconds=2,
        allowed_stages=frozenset({"P"}),
    )).generate(signal, psg_labels=labels)[0]
    assert window.stage == "P"
    assert window.stage_status == "assigned"


@pytest.mark.parametrize("policy", ["single_stage", "majority_stage", "mixed_stage"])
@pytest.mark.parametrize("alignment", ["sample_intervals", "epoch_origin"])
def test_psg_exclusions_and_explicit_stage_override_are_consistent(policy, alignment):
    if alignment == "epoch_origin":
        labels = PSGLabels(
            np.arange(30), ["P"] * 30, storage_sampling_rate=1,
            config=PSGConfig(epoch_origin_seconds=0),
        )
    else:
        labels = PSGLabels.from_epoch_intervals([StageInterval(0, 30, "P")])
    signal = HRSignal(np.arange(30), np.ones(30), storage_sampling_rate=1)

    excluded = WindowGenerator(WindowConfig(
        duration_seconds=30, start_seconds=0, end_seconds=30,
        stage_assignment_policy=policy,
    )).generate(signal, psg_labels=labels)[0]
    assert excluded.stage is None
    assert excluded.stage_rejection_reason == "stage_not_allowed"

    explicitly_included = WindowGenerator(WindowConfig(
        duration_seconds=30, start_seconds=0, end_seconds=30,
        stage_assignment_policy=policy,
        allowed_stages=frozenset({"P"}),
    )).generate(signal, psg_labels=labels)[0]
    assert explicitly_included.stage == "P"
    assert explicitly_included.stage_status == "assigned"


def test_finalized_stage_defaults_exclude_preparation_and_missing_but_keep_wake():
    signal = HRSignal(np.arange(5), np.ones(5), storage_sampling_rate=1)
    labels = PSGLabels.from_intervals([
        StageInterval(0, 1, "P"),
        StageInterval(1, 2, "W"),
        StageInterval(2, 3, "N2"),
        StageInterval(3, 4, "R"),
        StageInterval(4, 5, "Missing"),
    ])

    eligible = WindowGenerator(WindowConfig(
        duration_seconds=1,
        start_seconds=1,
        end_seconds=4,
        stage_assignment_policy="single_stage",
    )).generate(signal, psg_labels=labels)

    assert [(window.stage, window.stage_status) for window in eligible] == [
        ("W", "assigned"),
        ("N2", "assigned"),
        ("R", "assigned"),
    ]


def test_windows_do_not_cross_preparation_missing_or_recording_gaps():
    signal = HRSignal(
        [0, 1, 4, 5],
        [60, 61, 62, 63],
        storage_sampling_rate=1,
    )
    labels = PSGLabels.from_intervals([
        StageInterval(0, 2, "W"),
        StageInterval(2, 3, "P"),
        StageInterval(3, 6, "N2"),
    ])

    windows = WindowGenerator(WindowConfig(
        duration_seconds=3,
        start_seconds=0,
        end_seconds=6,
        allowed_stages=frozenset({"W", "N1", "N2", "N3", "R"}),
        stage_assignment_policy="majority_stage",
        incomplete_policy="reject",
    )).generate(signal, psg_labels=labels)

    accepted_stages = {
        window.stage for window in windows
        if window.accepted
    }
    assert accepted_stages <= {"W", "N1", "N2", "N3", "R"}


def test_wake_is_allowed_by_default_and_obeys_configured_or_explicit_filters():
    signal = HRSignal(np.arange(2), np.ones(2), storage_sampling_rate=1)
    labels = PSGLabels.from_intervals([StageInterval(0, 2, "W")])

    default = WindowGenerator(WindowConfig(
        duration_seconds=2, start_seconds=0, end_seconds=2,
    )).generate(signal, psg_labels=labels)[0]
    assert default.stage == "W"

    excluded_by_psg_config = PSGLabels.from_intervals(
        [StageInterval(0, 2, "W")],
        config=PSGConfig(excluded_stages=frozenset({"P", "W"})),
    )
    rejected = WindowGenerator(WindowConfig(
        duration_seconds=2, start_seconds=0, end_seconds=2,
    )).generate(signal, psg_labels=excluded_by_psg_config)[0]
    assert rejected.stage is None
    assert rejected.stage_rejection_reason == "stage_not_allowed"

    explicitly_included = WindowGenerator(WindowConfig(
        duration_seconds=2, start_seconds=0, end_seconds=2,
        allowed_stages=frozenset({"W"}),
    )).generate(signal, psg_labels=excluded_by_psg_config)[0]
    assert explicitly_included.stage == "W"


@pytest.mark.parametrize("policy", ["single_stage", "majority_stage", "mixed_stage"])
def test_missing_stage_uses_unknown_stage_policy_not_stage_assignment_policy(policy):
    signal = HRSignal(np.arange(2), np.ones(2), storage_sampling_rate=1)
    labels = PSGLabels.from_intervals([StageInterval(0, 2, "Missing")])

    rejected = WindowGenerator(WindowConfig(
        duration_seconds=2, start_seconds=0, end_seconds=2,
        stage_assignment_policy=policy,
    )).generate(signal, psg_labels=labels)[0]
    assert rejected.stage is None
    assert rejected.stage_rejection_reason == "insufficient_psg_coverage"

    allowed_labels = PSGLabels.from_intervals(
        [StageInterval(0, 2, "Missing")],
        config=PSGConfig(unknown_stage_policy="allow"),
    )
    allowed = WindowGenerator(WindowConfig(
        duration_seconds=2, start_seconds=0, end_seconds=2,
        stage_assignment_policy=policy,
    )).generate(signal, psg_labels=allowed_labels)[0]
    assert allowed.stage == "Missing"
    assert allowed.stage_status == "assigned"


def test_unknown_stage_allow_does_not_allow_unannotated_time():
    signal = HRSignal(np.arange(2), np.ones(2), storage_sampling_rate=1)
    labels = PSGLabels.from_intervals(
        [StageInterval(0, 1, "N2")],
        config=PSGConfig(unknown_stage_policy="allow"),
    )
    window = WindowGenerator(WindowConfig(
        duration_seconds=2, start_seconds=0, end_seconds=2,
        stage_assignment_policy="majority_stage",
    )).generate(signal, psg_labels=labels)[0]
    assert window.stage is None
    assert window.stage_rejection_reason == "insufficient_psg_coverage"


def test_epoch_origin_controls_stage_coverage_for_analysis_windows():
    timestamps = np.arange(5, 65, dtype=float)
    labels = PSGLabels(
        timestamps,
        ["N2"] * 30 + ["R"] * 30,
        storage_sampling_rate=1,
        config=PSGConfig(epoch_origin_seconds=5),
    )
    signal = HRSignal(timestamps, np.ones(len(timestamps)), storage_sampling_rate=1)
    windows = WindowGenerator(WindowConfig(
        duration_seconds=30, start_seconds=5, end_seconds=65,
    )).generate(signal, psg_labels=labels)
    assert [(window.start, window.end, window.stage) for window in windows] == [
        (5, 35, "N2"), (35, 65, "R"),
    ]
    assert all(window.stage_coverage == {window.stage: 1.0} for window in windows)


def test_missing_psg_coverage_is_not_assigned_as_a_sleep_stage():
    labels = PSGLabels.from_intervals([StageInterval(0, 5, "N2")])
    signal = HRSignal(np.arange(10), np.ones(10), storage_sampling_rate=1)
    window = WindowGenerator(WindowConfig(duration_seconds=10)).generate(
        signal, psg_labels=labels
    )[0]
    assert window.stage is None
    assert window.stage_status == "rejected"
    assert window.unannotated_stage_coverage == 0.5
    assert window.stage_rejection_reason == "insufficient_psg_coverage"


def test_coverage_includes_missing_and_qc_excluded_samples():
    signal = HRSignal(np.arange(10), [np.nan, 60, 61, 62, 63, 64, 65, 66, 67, 68],
                      storage_sampling_rate=1)
    qc_mask = np.array([True, True, True, False, True, True, True, True, True, True])
    processed = SignalPreprocessor().process(signal, qc_mask=qc_mask)
    window = WindowGenerator(WindowConfig(
        duration_seconds=10, minimum_valid_coverage=0.8,
    )).generate(processed)[0]
    signal_window = window.signals["HR"]
    assert signal_window.valid_sample_count == 8
    assert signal_window.valid_sample_percentage == 80
    assert signal_window.grid_row_coverage_percentage == 80
    assert signal_window.accepted

    stricter = WindowGenerator(WindowConfig(
        duration_seconds=10, minimum_valid_coverage=0.9,
    )).generate(processed)[0].signals["HR"]
    assert stricter.status == "rejected"
    assert stricter.rejection_reason == "insufficient_valid_coverage"


def test_empty_and_entirely_invalid_windows_are_rejected_gracefully():
    empty = HRSignal([], [])
    empty_windows = WindowGenerator(WindowConfig(
        duration_seconds=5, start_seconds=0, end_seconds=10,
    )).generate(empty)
    assert len(empty_windows) == 2
    assert all(window.signals["HR"].rejection_reason == "no_valid_samples"
               for window in empty_windows)

    invalid = HRSignal([0, 1, 2], [np.nan, np.inf, np.nan], storage_sampling_rate=1)
    result = WindowGenerator(WindowConfig(duration_seconds=3)).generate(invalid)[0]
    assert result.signals["HR"].valid_sample_count == 0
    assert not result.signals["HR"].accepted


def test_discontinuities_are_reported_and_never_concatenated():
    signal = HRSignal([0, 1, 2, 10, 11, 12], np.arange(6), storage_sampling_rate=1)
    rejected = WindowGenerator(WindowConfig(
        duration_seconds=12, start_seconds=0, end_seconds=12,
    )).generate(signal)[0].signals["HR"]
    assert rejected.status == "rejected"
    assert rejected.incomplete
    assert rejected.rejection_reason == "recording_discontinuity"
    assert len(rejected.segments) == 2
    assert [segment.timestamps.tolist() for segment in rejected.segments] == [
        [0.0, 1.0, 2.0], [10.0, 11.0],
    ]

    included = WindowGenerator(WindowConfig(
        duration_seconds=12, start_seconds=0, end_seconds=12,
        incomplete_policy="include",
    )).generate(signal)[0].signals["HR"]
    assert included.status == "incomplete"
    assert included.accepted
    assert len(included.segments) == 2


def test_multiple_signals_share_window_boundaries_and_report_independent_rates():
    timestamps = np.arange(128, dtype=float) / 64
    signals = {
        "BVP": BVPSignal(timestamps, np.arange(128, dtype=float)),
        "EDA": EDASignal(timestamps, np.repeat(np.arange(8, dtype=float), 16)),
    }
    windows = WindowGenerator(WindowConfig(duration_seconds=1)).generate_many(signals)
    assert len(windows) == 2
    assert all(set(window.signals) == {"BVP", "EDA"} for window in windows)
    assert windows[0].signals["BVP"].independent_observation_count == 64
    assert windows[0].signals["EDA"].independent_observation_count == 4
    assert [segment.timestamps.tolist() for segment in windows[0].signals["EDA"].segments] == [
        timestamps[:64].tolist(),
    ]

    summary = windows_to_dataframe(windows)
    assert len(summary) == 4
    assert "values" not in summary.columns


def test_one_signal_can_pass_when_another_signal_fails_coverage():
    timestamps = np.arange(64, dtype=float) / 64
    signals = {
        "BVP": BVPSignal(timestamps, np.arange(64, dtype=float)),
        "EDA": EDASignal(timestamps, np.ones(64)),
    }
    windows = WindowGenerator(WindowConfig(duration_seconds=1)).generate_many(
        signals,
        validity_masks={"EDA": np.zeros(64, dtype=bool)},
    )
    assert windows[0].signals["BVP"].accepted
    assert not windows[0].signals["EDA"].accepted
    assert windows[0].accepted


def test_window_generation_loads_only_requested_recording_channels(synthetic_data, monkeypatch):
    config, _ = synthetic_data
    recording = PatientRepository(config).get_patient("synthetic").recording
    reads = []
    read_csv = pd.read_csv

    def spy(*args, **kwargs):
        reads.append(tuple(kwargs["usecols"]))
        return read_csv(*args, **kwargs)

    monkeypatch.setattr(pd, "read_csv", spy)
    signal = recording.get_signal_interval("EDA", 12.139, 12.170331789012345)
    WindowGenerator(WindowConfig(duration_seconds=1)).generate(signal)
    assert reads == [("TIMESTAMP", "EDA")]


def test_csv_timestamp_precision_preserves_nonzero_interval_and_window_boundaries(
    synthetic_data,
):
    config, _ = synthetic_data
    recording = PatientRepository(config).get_patient("synthetic").recording
    start = 12.139081789012345
    middle = 12.154706789012345
    end = 12.170331789012345

    signal = recording.get_signal_interval("BVP", start, end)
    np.testing.assert_array_equal(signal.timestamps, [start, middle])
    assert signal.timestamps[0].hex() == start.hex()
    assert signal.timestamps[1].hex() == middle.hex()

    windows = WindowGenerator(WindowConfig(
        duration_seconds=end - start,
        start_seconds=start,
        end_seconds=end,
    )).generate(signal)
    assert len(windows) == 1
    assert windows[0].start == start
    assert windows[0].end == end
    assert windows[0].signals["BVP"].observed_sample_count == 2
