import numpy as np

from src.config import QualityConfig
from src.io.patient_repository import PatientRepository
from src.models.signals import ACCSignal, EDASignal, HRSignal, IBISignal
from src.quality import (
    AbruptChangeCheck, FlatlineCheck, MissingValueCheck, QualityController,
    QCStatus, RangeCheck, TimestampIntegrityCheck, reports_to_dataframe,
)


class TimestampFixture:
    name = "TEST"
    original_sampling_rate = None
    unit = ""
    signal_id = "timestamp-test"
    metadata = {}

    def __init__(self, timestamps, rate=1.0, values=None):
        self.timestamps = np.asarray(timestamps, dtype=float)
        self.storage_sampling_rate = rate
        self.values = np.zeros(len(self.timestamps)) if values is None else np.asarray(values)
        self.n_samples = len(self.timestamps)


def test_missing_values_flags_nan_and_infinities_without_mutating_signal():
    signal = HRSignal([0, 1, 2, 3], [60, np.nan, np.inf, 62])
    values_before = signal.values.copy()
    timestamps_before = signal.timestamps.copy()

    result = MissingValueCheck().run(signal)

    assert result.status is QCStatus.FAILED
    assert result.evaluated_samples == 4
    assert result.flagged_samples == 2
    assert result.flagged_percentage == 50
    assert result.validity_mask.tolist() == [True, False, False, True]
    np.testing.assert_array_equal(signal.values, values_before)
    np.testing.assert_array_equal(signal.timestamps, timestamps_before)


def test_timestamp_integrity_detects_duplicates_order_errors_and_gaps():
    signal = TimestampFixture([0, 1, 1, 0.5, 2])
    result = TimestampIntegrityCheck(tolerance_seconds=0.01).run(signal)

    assert result.status is QCStatus.FAILED
    reasons = {interval.reason for interval in result.flagged_intervals}
    assert reasons == {
        "duplicate_timestamp", "non_monotonic_timestamp", "unexpected_sampling_gap",
    }
    assert result.metrics["gap_count"] == 1
    gap = next(item for item in result.flagged_intervals
               if item.reason == "unexpected_sampling_gap")
    assert (gap.start, gap.end) == (1.5, 2.0)
    assert result.flagged_mask.tolist() == [False, False, True, True, False]


def test_timestamp_gap_between_selected_segments_is_not_recorded_as_corruption():
    signal = TimestampFixture([0, 1, 10, 11])
    result = TimestampIntegrityCheck().run(signal, {"segment_start_indices": (2,)})
    assert result.status is QCStatus.PASSED
    assert result.metrics["gap_count"] == 0


def test_resampled_channels_use_storage_rate_for_timestamp_integrity():
    timestamps = np.arange(64, dtype=float) / 64
    signal = EDASignal(timestamps, np.repeat([1.0, 1.1, 1.2, 1.3], 16))
    result = TimestampIntegrityCheck().run(signal)
    assert result.status is QCStatus.PASSED
    assert result.metrics["expected_sampling_rate"] == 64


def test_flatline_detects_constant_window_and_uses_original_observations():
    constant = HRSignal(np.arange(10), np.full(10, 60), storage_sampling_rate=1)
    result = FlatlineCheck(window_seconds=5, min_samples=3).run(constant)
    assert result.status is QCStatus.FAILED
    assert result.flagged_intervals

    timestamps = np.arange(4 * 64, dtype=float) / 64
    values = np.repeat(np.arange(16, dtype=float), 16)
    resampled_eda = EDASignal(timestamps, values)
    repeated_result = FlatlineCheck(window_seconds=1, min_samples=2).run(resampled_eda)
    assert repeated_result.status is QCStatus.PASSED
    assert repeated_result.flagged_samples == 0


def test_grid_aligned_ibi_is_not_flatline_checked_by_default():
    timestamps = np.arange(10 * 64, dtype=float) / 64
    ibi = IBISignal(timestamps, np.full(len(timestamps), 800.0))
    result = FlatlineCheck().run(ibi)
    assert result.status is QCStatus.SKIPPED
    assert ibi.representation == "grid_aligned"
    report = QualityController([MissingValueCheck()]).run(ibi)
    assert report.signal_metadata["representation"] == "grid_aligned"


def test_flatline_supports_individual_acc_axes():
    timestamps = np.arange(10, dtype=float)
    values = np.column_stack((np.ones(10), np.arange(10), np.arange(10) * 2))
    signal = ACCSignal(timestamps, values, storage_sampling_rate=1)
    axis_result = FlatlineCheck(window_seconds=5, min_samples=3, axis="ACC_X").run(signal)
    changing_axis_result = FlatlineCheck(
        window_seconds=5, min_samples=3, axis="ACC_Y"
    ).run(signal)
    assert axis_result.status is QCStatus.FAILED
    assert changing_axis_result.status is QCStatus.PASSED


def test_abrupt_change_flags_only_the_change_endpoint():
    signal = HRSignal([0, 1, 2, 3], [60, 61, 62, 100], storage_sampling_rate=1)
    values_before = signal.values.copy()
    result = AbruptChangeCheck(absolute_threshold=20).run(signal)
    assert result.flagged_mask.tolist() == [False, False, False, True]
    assert result.validity_mask.tolist() == [True, True, True, False]
    assert len(result.flagged_intervals) == 1
    np.testing.assert_array_equal(signal.values, values_before)


def test_abrupt_change_supports_a_robust_data_derived_threshold():
    values = np.ones(100)
    values[50] = 100
    signal = HRSignal(np.arange(100), values, storage_sampling_rate=1)
    result = AbruptChangeCheck(robust_multiplier=3).run(signal)
    assert result.metrics["robust_threshold"] == 0
    assert result.flagged_mask[50]
    assert result.flagged_mask[51]


def test_abrupt_change_does_not_compare_across_gaps():
    signal = TimestampFixture([0, 1, 10, 11], values=[0, 0, 100, 100])
    result = AbruptChangeCheck(absolute_threshold=5).run(
        signal, {"segment_start_indices": (2,)}
    )
    assert result.status is QCStatus.PASSED
    assert result.flagged_samples == 0


def test_range_check_is_skipped_without_bounds_and_flags_configured_values():
    signal = HRSignal([0, 1, 2], [40, 60, 220])
    skipped = RangeCheck().run(signal)
    assert skipped.status is QCStatus.SKIPPED
    assert skipped.validity_mask is None

    report = QualityController(
        [RangeCheck()],
        config=QualityConfig(check_parameters={
            "range": {"HR": {"lower": 50, "upper": 200}},
        }),
    ).run(signal)
    result = report.results[0]
    assert result.flagged_mask.tolist() == [True, False, True]
    assert result.metrics["observed_minimum"] == 40
    assert result.metrics["observed_maximum"] == 220


def test_default_quality_config_runs_only_missing_and_timestamp_checks():
    signal = HRSignal([0, 1, 2], [60, 61, 62], storage_sampling_rate=1)
    report = QualityController().run(signal)
    results = {result.check_name: result for result in report.results}

    assert results["missing_values"].status is QCStatus.PASSED
    assert results["timestamp_integrity"].status is QCStatus.PASSED
    for check_name in ("flatline", "abrupt_change", "range"):
        assert results[check_name].status is QCStatus.SKIPPED
        assert results[check_name].reason == "Disabled by QualityConfig"


def test_check_parameters_enable_only_the_configured_signal_and_exclusions_scope():
    config = QualityConfig(
        check_parameters={"range": {"HR": {"lower": 50}}},
        exclusionary_checks_by_signal={"HR": frozenset({"range"})},
    )
    controller = QualityController(config=config)
    hr_report = controller.run(
        HRSignal([0, 1, 2], [40, 60, 61], storage_sampling_rate=1)
    )
    acc_report = controller.run(
        ACCSignal([0, 1, 2], np.ones((3, 3)), storage_sampling_rate=1)
    )
    hr_results = {result.check_name: result for result in hr_report.results}
    acc_results = {result.check_name: result for result in acc_report.results}

    assert hr_results["range"].status is QCStatus.FAILED
    assert "range" in hr_report.exclusionary_checks
    assert hr_report.combined_validity_mask().tolist() == [False, True, True]
    assert acc_results["range"].status is QCStatus.SKIPPED
    assert acc_results["range"].reason == "Disabled by QualityConfig"
    assert "range" not in acc_report.exclusionary_checks
    assert acc_report.combined_validity_mask().tolist() == [True, True, True]


def test_disabled_and_skipped_checks_do_not_produce_validity_mask():
    signal = HRSignal([0, 1], [60, 61])
    config = QualityConfig(enabled_checks=frozenset())
    report = QualityController(config=config).run(signal)
    assert all(result.status is QCStatus.SKIPPED for result in report.results)
    assert report.combined_validity_mask() is None


def test_combined_mask_uses_only_configured_exclusionary_checks():
    signal = HRSignal([0, 1, 2], [60, np.nan, 220])
    controller = QualityController(
        [MissingValueCheck(), RangeCheck(lower=50, upper=200)],
        config=QualityConfig(
            enabled_checks=frozenset({"missing_values", "range"}),
            exclusionary_checks=frozenset({"missing_values"}),
        ),
    )
    report = controller.run(signal)
    np.testing.assert_array_equal(report.combined_validity_mask(), [True, False, True])
    np.testing.assert_array_equal(
        report.combined_validity_mask({"missing_values", "range"}),
        [True, False, False],
    )
    incomplete = QualityController(
        [RangeCheck(lower=0, upper=100)],
        config=QualityConfig(exclusionary_checks=frozenset({"missing_values", "range"})),
    ).run(signal)
    assert incomplete.combined_validity_mask() is None


def test_empty_and_all_missing_signals_are_reported_without_false_validity():
    empty = HRSignal([], [])
    empty_result = MissingValueCheck().run(empty)
    assert empty_result.status is QCStatus.SKIPPED
    assert empty_result.validity_mask is None

    missing = HRSignal([0, 1], [np.nan, np.inf])
    result = MissingValueCheck().run(missing)
    assert result.status is QCStatus.FAILED
    assert result.flagged_samples == 2
    assert result.validity_mask.tolist() == [False, False]


def test_multiple_signal_summaries_and_recording_integration(synthetic_data):
    config, _ = synthetic_data
    recording = PatientRepository(config).get_patient("synthetic").recording
    controller = QualityController([MissingValueCheck()])
    reports = controller.run_recording(
        recording, ["EDA"], interval=(12.139, 12.170331789012345)
    )
    assert len(reports) == 1
    assert reports[0].signal_name == "EDA"
    assert reports[0].sample_count == 2
    table = reports_to_dataframe(reports)
    assert list(table["signal_name"]) == ["EDA"]
    assert table.loc[0, "flagged_samples"] == 1

    multiple = controller.run_many([
        HRSignal([0, 1], [60, 61]),
        HRSignal([0, 1], [np.nan, 60], signal_id="second"),
    ])
    multiple_table = reports_to_dataframe(multiple)
    assert set(multiple_table["signal_id"]) == {"HR", "second"}
