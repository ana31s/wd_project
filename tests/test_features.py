import numpy as np
import pandas as pd
import pytest

from src.config import FeatureConfig, WindowConfig
from src.features import (
    ACCFeatureExtractor,
    FeatureAggregator,
    FeatureExtractionController,
    FeatureInput,
    FeatureStatus,
    StatisticalFeatureExtractor,
)
from src.io.patient_repository import PatientRepository
from src.models.psg_labels import PSGLabels, StageInterval
from src.models.signals import ACCSignal, BVPSignal, EDASignal, HRSignal, IBISignal
from src.processing import WindowGenerator
from src.processing import SignalPreprocessor
from src.config import PreprocessingConfig, QualityConfig
from src.quality import AbruptChangeCheck, MissingValueCheck, QualityController


def test_statistical_features_and_ddof_conventions():
    signal = BVPSignal(np.arange(5), [1, 2, 3, 4, 5], storage_sampling_rate=1)
    config = FeatureConfig(
        enabled_signals=frozenset({"BVP"}),
        enabled_extractors=frozenset({"statistical"}),
        statistics=("mean", "median", "std", "variance", "min", "max", "q25", "q75", "iqr"),
        ddof=0,
    )
    result = StatisticalFeatureExtractor(config).extract(signal)
    assert result.status is FeatureStatus.EXTRACTED
    assert result.features == {
        "mean": 3.0, "median": 3.0, "std": np.sqrt(2),
        "variance": 2.0, "min": 1.0, "max": 5.0,
        "q25": 2.0, "q75": 4.0, "iqr": 2.0,
    }

    sample_std = StatisticalFeatureExtractor(FeatureConfig(
        enabled_signals=frozenset({"BVP"}),
        enabled_extractors=frozenset({"statistical"}),
        statistics=("std",),
        ddof=1,
    )).extract(signal)
    assert sample_std.features["std"] == pytest.approx(np.sqrt(2.5))

    optional = StatisticalFeatureExtractor(FeatureConfig(
        enabled_signals=frozenset({"BVP"}),
        enabled_extractors=frozenset({"statistical"}),
        statistics=("q05", "q95", "range"),
    )).extract(signal)
    assert optional.features["q05"] == pytest.approx(1.2)
    assert optional.features["q95"] == pytest.approx(4.8)
    assert optional.features["range"] == 4


def test_missing_values_and_qc_mask_are_excluded_without_mutation():
    signal = EDASignal(
        np.arange(4), [1.0, np.nan, 3.0, 100.0], storage_sampling_rate=1,
    )
    original = signal.values.copy()
    result = StatisticalFeatureExtractor(FeatureConfig(
        enabled_signals=frozenset({"EDA"}),
        enabled_extractors=frozenset({"statistical"}),
        statistics=("mean", "std"),
    )).extract(signal, np.array([True, True, True, False]))

    assert result.stored_rows == 4
    assert result.valid_grid_rows == 2
    assert result.candidate_observations == 4
    assert result.valid_observations == 2
    assert result.valid_data_percentage == 50
    assert result.features["mean"] == 2
    np.testing.assert_array_equal(signal.values, original)


def test_one_or_zero_valid_observations_produce_nan_or_insufficient_status():
    signal = HRSignal([0], [60], storage_sampling_rate=1)
    config = FeatureConfig(
        enabled_signals=frozenset({"HR"}),
        enabled_extractors=frozenset({"statistical"}),
        statistics=("mean", "std", "variance"),
    )
    one = StatisticalFeatureExtractor(config).extract(signal)
    assert one.status is FeatureStatus.EXTRACTED
    assert one.features["mean"] == 60
    assert np.isnan(one.features["std"])
    assert np.isnan(one.features["variance"])

    zero = StatisticalFeatureExtractor(config).extract(
        signal, np.array([False]),
    )
    assert zero.status is FeatureStatus.INSUFFICIENT_DATA
    assert all(np.isnan(value) for value in zero.features.values())
    empty = HRSignal([], [])
    empty_result = StatisticalFeatureExtractor(config).extract(empty)
    assert empty_result.status is FeatureStatus.INSUFFICIENT_DATA
    assert empty_result.candidate_observations == 0
    missing = HRSignal([0, 1], [np.nan, np.inf], storage_sampling_rate=1)
    missing_result = StatisticalFeatureExtractor(config).extract(missing)
    assert missing_result.status is FeatureStatus.INSUFFICIENT_DATA
    assert missing_result.valid_grid_rows == 0
    assert missing_result.valid_observations == 0


def test_diagnostic_only_qc_flags_do_not_exclude_features():
    signal = HRSignal([0, 1, 2, 3], [60, 61, 100, 101], storage_sampling_rate=1)
    qc = QualityController(
        [MissingValueCheck(), AbruptChangeCheck()],
        config=QualityConfig(
            enabled_checks=frozenset({"missing_values", "abrupt_change"}),
            exclusionary_checks=frozenset({"missing_values"}),
            check_parameters={"abrupt_change": {"HR": {"absolute_threshold": 10}}},
        ),
    ).run(signal)
    processed = SignalPreprocessor(PreprocessingConfig()).process(signal, qc_report=qc)
    result = FeatureExtractionController(FeatureConfig(
        enabled_signals=frozenset({"HR"}),
        enabled_extractors=frozenset({"statistical"}),
        statistics=("mean",),
    )).extract_signal(processed)[0]
    assert result.valid_observations == 4
    assert result.features["mean"] == 80.5
    assert result.parameters["quality_metadata"]["exclusionary_checks"] == (
        "missing_values",
    )


def test_resampled_hr_counts_independent_observations_without_value_deduplication():
    timestamps = np.arange(128, dtype=float) / 64
    values = np.repeat([70.0, 70.0], 64)
    hr = HRSignal(timestamps, values)
    result = FeatureExtractionController(FeatureConfig(
        enabled_signals=frozenset({"HR"}),
        enabled_extractors=frozenset({"statistical"}),
        statistics=("mean",),
    )).extract_signal(hr)[0]
    assert result.stored_rows == 128
    assert result.valid_grid_rows == 128
    assert result.candidate_observations == 2
    assert result.valid_observations == 2
    assert result.features["mean"] == 70

    bvp = BVPSignal(timestamps, np.ones(128))
    bvp_result = FeatureExtractionController(FeatureConfig(
        enabled_signals=frozenset({"BVP"}),
        enabled_extractors=frozenset({"statistical"}),
        statistics=("mean",),
    )).extract_signal(bvp)[0]
    assert bvp_result.candidate_observations == 128


def test_lower_rate_eda_uses_sampling_metadata_not_repeated_values():
    timestamps = np.arange(64, dtype=float) / 64
    signal = EDASignal(timestamps, np.repeat([1.0, 1.0, 2.0, 2.0], 16))
    result = FeatureExtractionController(FeatureConfig(
        enabled_signals=frozenset({"EDA"}),
        enabled_extractors=frozenset({"statistical"}),
        statistics=("mean",),
    )).extract_signal(signal)[0]
    assert result.stored_rows == 64
    assert result.candidate_observations == 4
    assert result.valid_observations == 4
    assert result.features["mean"] == 1.5


def test_acc_axes_and_magnitude_use_the_same_synchronized_rows():
    signal = ACCSignal(
        [0, 0.5, 1],
        [[3, 0, 0], [0, 4, 0], [0, 0, 12]],
        storage_sampling_rate=2,
    )
    result = ACCFeatureExtractor(FeatureConfig(
        enabled_signals=frozenset({"ACC"}),
        enabled_extractors=frozenset({"acc"}),
        statistics=("mean",),
    )).extract(signal)
    assert result.features == {
        "X_mean": 1.0, "Y_mean": 4 / 3, "Z_mean": 4.0,
        "magnitude_mean": 19 / 3,
    }

    with pytest.raises(ValueError, match="aligned to timestamps"):
        FeatureInput(
            name="ACC",
            timestamps=np.array([0.0, 1.0]),
            values=np.ones((3, 3)),
            storage_sampling_rate=1,
            original_sampling_rate=1,
            unit="g",
        )


def test_grid_ibi_is_skipped_for_descriptive_and_hrv_extractors():
    config = FeatureConfig(
        enabled_signals=frozenset({"IBI"}),
        enabled_extractors=frozenset({"ibi_descriptive", "hrv"}),
        statistics=("mean",),
    )
    signal = IBISignal(np.arange(64) / 64, np.full(64, 800.0))
    results = {
        result.extractor_name: result
        for result in FeatureExtractionController(config).extract_signal(signal)
    }
    assert results["ibi_descriptive"].status is FeatureStatus.SKIPPED
    assert results["hrv"].status is FeatureStatus.SKIPPED
    assert "not_a_validated_beat_sequence" in results["hrv"].reason

    validated = IBISignal(
        [0.0, 0.9, 2.0], [800.0, 900.0, 1000.0], storage_sampling_rate=None,
    )
    validated_results = FeatureExtractionController(config).extract_signal(validated)
    descriptive = next(item for item in validated_results if item.extractor_name == "ibi_descriptive")
    assert descriptive.status is FeatureStatus.EXTRACTED
    assert descriptive.features["descriptive_mean"] == pytest.approx(900)
    hrv = next(item for item in validated_results if item.extractor_name == "hrv")
    assert hrv.status is FeatureStatus.SKIPPED
    assert "out_of_scope" in hrv.reason


def test_accepted_and_rejected_windows_respect_extraction_policy():
    signal = HRSignal(np.arange(4), [60, 62, 64, 66], storage_sampling_rate=1)
    config = WindowConfig(
        duration_seconds=2, minimum_valid_coverage=0.9,
    )
    windows = WindowGenerator(config).generate(
        signal,
        patient_id="synthetic",
        recording_id="night",
        validity_mask=np.array([True, True, True, False]),
    )
    assert windows[0].accepted
    assert not windows[1].accepted

    controller = FeatureExtractionController(FeatureConfig(
        enabled_signals=frozenset({"HR"}),
        enabled_extractors=frozenset({"statistical"}),
        statistics=("mean",),
    ))
    extracted = controller.extract_windows(windows)
    assert extracted.iloc[0]["status"] == "extracted"
    assert extracted.iloc[0]["HR" if "HR" in extracted else "mean"] == 61
    assert extracted.iloc[1]["status"] == "skipped"

    include = FeatureExtractionController(FeatureConfig(
        enabled_signals=frozenset({"HR"}),
        enabled_extractors=frozenset({"statistical"}),
        statistics=("mean",),
        minimum_valid_coverage=0.9,
        include_rejected_windows=True,
    )).extract_windows(windows)
    assert include.iloc[1]["status"] == "insufficient_data"


def test_stage_and_patient_aggregation_uses_source_samples_and_preserves_groups():
    timestamps = np.arange(6, dtype=float)
    signal = HRSignal(timestamps, [60, 70, 100, 80, 90, 110], storage_sampling_rate=1)
    labels = PSGLabels.from_intervals([
        StageInterval(0, 2, "N1"),
        StageInterval(2, 4, "R"),
        StageInterval(4, 6, "N2"),
    ])
    windows = WindowGenerator(WindowConfig(
        duration_seconds=4, overlap_seconds=2,
    )).generate(signal, psg_labels=labels, patient_id="p1", recording_id="night")
    config = FeatureConfig(
        enabled_signals=frozenset({"HR"}),
        enabled_extractors=frozenset({"statistical"}),
        statistics=("mean", "std"),
    )
    tables = FeatureAggregator(config).aggregate_recording(
        {"HR": signal},
        patient_id="p1",
        recording_id="night",
        psg_labels=labels,
        windows=windows,
    )
    patient = tables.patient_features.iloc[0]
    assert patient["HR_mean_rem"] == 90
    assert patient["HR_mean_nrem"] == 82.5
    assert patient["HR_mean_sleep"] == 85
    assert patient["HR_std_sleep"] == pytest.approx(np.std(signal.values))
    assert patient["HR_mean_n1"] == 65
    assert patient["HR_mean_n2"] == 100
    assert len(tables.window_features) > 1
    assert set(tables.stage_features["stage"]) >= {"R", "N1", "N2", "REM", "NREM", "sleep"}


def test_patient_aggregation_has_eligible_stage_pooling_wake_rem_and_nrem():
    timestamps = np.arange(7, dtype=float)
    signal = HRSignal(timestamps, [50, 60, 70, 80, 90, 100, 110],
                      storage_sampling_rate=1)
    labels = PSGLabels.from_intervals([
        StageInterval(0, 1, "W"),
        StageInterval(1, 4, "N2"),
        StageInterval(4, 6, "R"),
        StageInterval(6, 7, "P"),
    ])
    config = FeatureConfig(
        enabled_signals=frozenset({"HR"}),
        enabled_extractors=frozenset({"statistical"}),
        statistics=("mean",),
    )
    tables = FeatureAggregator(config).aggregate_recording(
        {"HR": signal},
        patient_id="p-eligible",
        psg_labels=labels,
    )
    patient = tables.patient_features.iloc[0]
    assert patient["HR_mean_eligible"] == 75
    assert patient["HR_mean_w"] == 50
    assert patient["HR_valid_observation_count_eligible"] == 6
    assert {"W", "eligible"} <= set(tables.stage_features["stage"])


def test_unequal_valid_coverage_has_exact_direct_stage_statistics():
    signal = HRSignal([0, 1, 2], [1, 3, 100], storage_sampling_rate=1)
    labels = PSGLabels.from_intervals([StageInterval(0, 3, "N1")])
    tables = FeatureAggregator(FeatureConfig(
        enabled_signals=frozenset({"HR"}),
        enabled_extractors=frozenset({"statistical"}),
        statistics=("mean", "std"),
    )).aggregate_recording(
        {"HR": signal},
        patient_id="p2",
        psg_labels=labels,
        validity_masks={"HR": np.array([True, True, False])},
    )
    patient = tables.patient_features.iloc[0]
    assert patient["HR_mean_sleep"] == 2
    assert patient["HR_std_sleep"] == 1
    sleep_row = tables.stage_features.query("stage == 'sleep'").iloc[0]
    assert sleep_row["stored_rows"] == 3
    assert sleep_row["valid_grid_rows"] == 2
    assert sleep_row["candidate_observations"] == 3
    assert sleep_row["valid_observations"] == 2
    assert sleep_row["valid_data_percentage"] == pytest.approx(200 / 3)
    assert patient["HR_valid_observation_count_sleep"] == 2
    assert patient["HR_candidate_observation_count_sleep"] == 3
    assert patient["HR_valid_coverage_fraction_sleep"] == pytest.approx(2 / 3)
    assert patient["HR_valid_analyzed_duration_seconds_sleep"] == 2


@pytest.mark.parametrize(
    ("policy", "expected_candidates", "expected_valid", "expected_duration"),
    [
        ("independent_observations", 8, 7, 1.75),
        ("stored_grid", 128, 127, 127 / 64),
    ],
)
def test_patient_coverage_uses_observations_for_configured_sampling_policy(
    policy, expected_candidates, expected_valid, expected_duration,
):
    timestamps = np.arange(128, dtype=float) / 64
    signal = EDASignal(timestamps, np.repeat(np.arange(8, dtype=float), 16))
    labels = PSGLabels.from_intervals([StageInterval(0, 2, "N2")])
    validity = np.ones(len(timestamps), dtype=bool)
    validity[0] = False
    tables = FeatureAggregator(FeatureConfig(
        enabled_signals=frozenset({"EDA"}),
        enabled_extractors=frozenset({"statistical"}),
        statistics=("mean",),
        resampling_policy=policy,
        output_levels=frozenset({"patient"}),
    )).aggregate_recording(
        {"EDA": signal},
        patient_id="p4",
        psg_labels=labels,
        validity_masks={"EDA": validity},
    )
    patient = tables.patient_features.iloc[0]
    assert patient["EDA_candidate_observation_count_sleep"] == expected_candidates
    assert patient["EDA_valid_observation_count_sleep"] == expected_valid
    assert patient["EDA_valid_coverage_fraction_sleep"] == pytest.approx(
        expected_valid / expected_candidates
    )
    assert patient["EDA_valid_analyzed_duration_seconds_sleep"] == pytest.approx(
        expected_duration
    )


def test_patient_coverage_does_not_treat_grid_aligned_ibi_as_independent():
    timestamps = np.arange(128, dtype=float) / 64
    signal = IBISignal(timestamps, np.full(len(timestamps), 800.0))
    labels = PSGLabels.from_intervals([StageInterval(0, 2, "N2")])
    tables = FeatureAggregator(FeatureConfig(
        enabled_signals=frozenset({"IBI"}),
        enabled_extractors=frozenset({"ibi_descriptive"}),
        statistics=("mean",),
        resampling_policy="stored_grid",
        output_levels=frozenset({"patient"}),
    )).aggregate_recording(
        {"IBI": signal},
        patient_id="p6",
        psg_labels=labels,
    )
    patient = tables.patient_features.iloc[0]
    assert patient["IBI_candidate_observation_count_sleep"] == 0
    assert patient["IBI_valid_observation_count_sleep"] == 0
    assert pd.isna(patient["IBI_valid_coverage_fraction_sleep"])
    assert pd.isna(patient["IBI_valid_analyzed_duration_seconds_sleep"])


def test_missing_stage_and_unavailable_signal_remain_missing_with_reasons():
    signal = HRSignal([0, 1], [60, 70], storage_sampling_rate=1)
    labels = PSGLabels.from_intervals([StageInterval(0, 2, "N1")])
    tables = FeatureAggregator(FeatureConfig(
        enabled_signals=frozenset({"HR", "EDA"}),
        enabled_extractors=frozenset({"statistical"}),
        statistics=("mean",),
    )).aggregate_recording(
        {"HR": signal},
        patient_id="p3",
        psg_labels=labels,
    )
    patient = tables.patient_features.iloc[0]
    assert np.isnan(patient["HR_mean_rem"])
    assert patient["missing_feature_reasons"]["HR_mean_rem"] == "no_valid_observations_in_stage"
    assert np.isnan(patient["EDA_mean_sleep"])
    assert patient["missing_feature_reasons"]["EDA_mean_sleep"] == "signal_unavailable"
    assert patient["HR_candidate_observation_count_rem"] == 0
    assert pd.isna(patient["HR_valid_coverage_fraction_rem"])
    assert pd.isna(patient["EDA_candidate_observation_count_sleep"])
    assert patient["patient_id"] == "p3"


def test_discontinuous_segments_only_support_distributional_features():
    signal = HRSignal([0, 1, 2, 10, 11, 12], [1, 3, 5, 7, 9, 11],
                      storage_sampling_rate=1)
    result = FeatureExtractionController(FeatureConfig(
        enabled_signals=frozenset({"HR"}),
        enabled_extractors=frozenset({"statistical"}),
        statistics=("mean", "std"),
    )).extract_segments(signal, [(0, 2), (4, 6)])[0]
    assert result.features["mean"] == 6
    assert result.candidate_observations == 4
    assert not any("difference" in name or "rmssd" in name for name in result.features)


def test_extraction_from_selected_processed_segments_reports_selected_coverage():
    from src.config import PreprocessingConfig
    from src.processing import SignalPreprocessor

    timestamps = np.arange(128, dtype=float) / 64
    signal = EDASignal(timestamps, np.repeat(np.arange(8, dtype=float), 16))
    processed = SignalPreprocessor(PreprocessingConfig(
        start_seconds=0.25, end_seconds=0.75,
    )).process(signal)
    result = FeatureExtractionController(FeatureConfig(
        enabled_signals=frozenset({"EDA"}),
        enabled_extractors=frozenset({"statistical"}),
        statistics=("mean",),
    )).extract_signal(processed)[0]
    assert result.stored_rows == 32
    assert result.valid_grid_rows == 32
    assert result.candidate_observations == 2
    assert result.valid_observations == 2
    assert result.valid_data_percentage == 100


def test_selected_channel_extraction_does_not_load_unrelated_columns(
    synthetic_data, monkeypatch,
):
    config, _ = synthetic_data
    recording = PatientRepository(config).get_patient("synthetic").recording
    reads = []
    read_csv = pd.read_csv

    def spy(*args, **kwargs):
        reads.append(tuple(kwargs["usecols"]))
        return read_csv(*args, **kwargs)

    monkeypatch.setattr(pd, "read_csv", spy)
    signal = recording.get_signal("HR")
    FeatureExtractionController(FeatureConfig(
        enabled_signals=frozenset({"HR"}),
        enabled_extractors=frozenset({"statistical"}),
        statistics=("mean",),
    )).extract_signal(signal)
    assert reads == [("TIMESTAMP", "HR")]


def test_feature_tables_export_csv_without_overwriting(tmp_path):
    signal = HRSignal([0, 1], [60, 70], storage_sampling_rate=1)
    labels = PSGLabels.from_intervals([StageInterval(0, 2, "N1")])
    tables = FeatureAggregator(FeatureConfig(
        enabled_signals=frozenset({"HR"}),
        enabled_extractors=frozenset({"statistical"}),
        statistics=("mean",),
    )).aggregate_recording({"HR": signal}, patient_id="p", psg_labels=labels)
    paths = tables.export_csv(tmp_path / "features")
    assert set(paths) == {
        "segment_features", "window_features", "stage_features", "patient_features",
    }
    assert all(path.exists() for path in paths.values())
    with pytest.raises(FileExistsError, match="already exists"):
        tables.export_csv(tmp_path / "features")


def test_segment_output_is_included_in_aggregation_and_combines_validity_masks():
    signal = HRSignal(
        [0, 1, 10, 11], [1, 3, 7, 9], storage_sampling_rate=1,
    )
    processed = SignalPreprocessor().process(
        signal, qc_mask=np.array([True, True, True, False])
    )
    config = FeatureConfig(
        enabled_signals=frozenset({"HR"}),
        enabled_extractors=frozenset({"statistical"}),
        statistics=("mean",),
        output_levels=frozenset({"segment"}),
    )
    tables = FeatureAggregator(config).aggregate_recording(
        {"HR": processed},
        patient_id="p5",
        psg_labels=None,
        recording_id="night",
        validity_masks={"HR": np.array([True, False, True, True])},
    )
    assert tables.window_features.empty
    assert tables.stage_features.empty
    assert tables.patient_features.empty
    assert len(tables.segment_features) == 1
    row = tables.segment_features.iloc[0]
    assert row["segment_scope"] == "selected_contiguous_segments"
    assert row["candidate_observations"] == 4
    assert row["valid_observations"] == 2
    assert row["mean"] == 4


def test_output_levels_can_disable_window_and_stage_tables():
    signal = HRSignal([0, 1], [60, 70], storage_sampling_rate=1)
    labels = PSGLabels.from_intervals([StageInterval(0, 2, "N1")])
    config = FeatureConfig(
        enabled_signals=frozenset({"HR"}),
        enabled_extractors=frozenset({"statistical"}),
        statistics=("mean",),
        output_levels=frozenset({"patient"}),
    )
    tables = FeatureAggregator(config).aggregate_recording(
        {"HR": signal},
        patient_id="p",
        psg_labels=labels,
        windows=WindowGenerator(WindowConfig(duration_seconds=1)).generate(signal),
    )
    assert tables.window_features.empty
    assert tables.stage_features.empty
    assert tables.patient_features.iloc[0]["HR_mean_sleep"] == 65
