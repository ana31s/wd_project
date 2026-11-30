import json

import numpy as np
import pandas as pd
import pytest

from src.config import DataConfig, ELIGIBLE_STAGES, QualityConfig, WindowConfig
from src.io.patient_repository import PatientRepository
from src.models.patient_info import PatientInfo, extract_hypertension_status
from src.models.psg_labels import PSGConfig, PSGLabels, StageInterval
from src.models.signals import HRSignal
from src.quality.calibration import (
    ahi_group_labels,
    combine_signal_rejections,
    file_sha256,
    cohort_retention_summary,
    evaluate_signal_windows,
    participant_retention_summary,
    process_qc_cohort,
    select_calibration_subset,
    stage_retention_summary,
)
from scripts.preprocess_participant_info import preprocess_participant_info


def test_hypertension_extraction_preserves_unknown_and_explicit_negation():
    assert extract_hypertension_status(None) == "unknown"
    assert extract_hypertension_status("") == "unknown"
    assert extract_hypertension_status("HTN") == "reported"
    assert extract_hypertension_status("History of high blood pressure") == "reported"
    assert extract_hypertension_status("hyper-tension") == "reported"
    assert extract_hypertension_status("no hypertension") == "not_reported"
    assert extract_hypertension_status("denies hypertention") == "not_reported"
    assert extract_hypertension_status("family history of hypertension") == "unknown"
    assert extract_hypertension_status("possible HTN") == "unknown"
    assert extract_hypertension_status("HTN status unclear") == "unknown"
    assert extract_hypertension_status("no hypertension, but HTN") == "unknown"
    assert extract_hypertension_status("HTN?") == "unknown"
    assert extract_hypertension_status("hypertension not reported") == "not_reported"
    assert extract_hypertension_status("no hypertension. diagnosed with HTN") == "unknown"


def test_ahi_group_boundaries_are_left_closed_and_configurable():
    assert ahi_group_labels(14.99) == ("<15", "5-<15")
    assert ahi_group_labels(15) == (">=15", ">=15")
    assert ahi_group_labels(5) == ("<15", "5-<15")
    assert ahi_group_labels(None) == (None, None)
    assert ahi_group_labels(10, binary_threshold=10)[0] == ">=10"


def test_participant_preprocessing_exports_configurable_ahi_and_hypertension(tmp_path):
    source = tmp_path / "participants.csv"
    source.write_text(
        "SID,AHI,MEDICAL_HISTORY\n"
        "S1,14.9,hypertension\n"
        "S2,15,no hypertension\n"
        "S3,,\n",
        encoding="utf-8",
    )
    result = preprocess_participant_info(source, binary_ahi_threshold=15)
    assert result["binary_AHI_category"].tolist()[:2] == ["<15", ">=15"]
    assert pd.isna(result.loc[2, "binary_AHI_category"])
    assert result["hypertension_status"].tolist() == [
        "reported", "not_reported", "unknown",
    ]


def test_reproducible_subset_stratifies_using_ahi_and_history():
    info = {
        f"S{index:03d}": PatientInfo(
            patient_id=f"S{index:03d}",
            ahi=float(index * 2),
            medical_history="hypertension" if index % 2 else None,
        )
        for index in range(1, 16)
    }
    ids = tuple(info)
    first = select_calibration_subset(info, ids, size=10, seed=41)
    second = select_calibration_subset(info, ids, size=10, seed=41)
    assert first == second
    assert len(first) == len(set(first)) == 10
    assert set(first) <= set(ids)


def test_window_calibration_rejects_mixed_and_excluded_stage_windows_separately():
    signal = HRSignal(np.arange(40), np.full(40, 60.0), storage_sampling_rate=1)
    labels = PSGLabels.from_intervals([
        StageInterval(0, 5, "N2"),
        StageInterval(5, 10, "R"),
        StageInterval(10, 20, "W"),
        StageInterval(20, 30, "P"),
        StageInterval(30, 40, "Missing"),
    ])
    config = QualityConfig(
        enabled_checks=frozenset({
            "missing_values", "timestamp_integrity", "flatline",
        }),
        exclusionary_checks=frozenset({"missing_values", "timestamp_integrity"}),
    )
    window_config = WindowConfig(
        duration_seconds=10,
        start_seconds=0,
        end_seconds=40,
        minimum_valid_coverage=1.0,
        stage_assignment_policy="mixed_stage",
        allowed_stages=ELIGIBLE_STAGES,
        incomplete_policy="reject",
    )
    frame, report, _ = evaluate_signal_windows(
        signal,
        patient_id="S001",
        labels=labels,
        quality_config=config,
        window_config=window_config,
        config_id="test",
        active_rejection_checks={"flatline"},
        ahi=15,
        medical_history=None,
    )
    assert frame["stage_eligible"].tolist() == [True, True, False, False]
    assert frame["stage_group"].tolist() == ["Mixed", "W", "Unknown", "Unknown"]
    assert frame["signal_rejected"].tolist()[:2] == [True, True]
    assert bool(frame.loc[0, "qc_flag_flatline"])
    assert report.results[2].flagged_samples == 40

    participant = participant_retention_summary(frame)
    assert participant.loc[0, "eligible_windows"] == 2
    assert participant.loc[0, "rejected_windows"] == 2
    assert participant.loc[0, "rejected_percentage"] == 100
    assert participant.loc[0, "hypertension_status"] == "unknown"

    stage_summary = stage_retention_summary(frame)
    assert set(stage_summary["stage_group"]) == {"W"}
    cohort = cohort_retention_summary(participant)
    assert cohort.loc[0, "median_rejected_percentage"] == 100


def test_empty_retention_and_missing_group_data_are_safe():
    empty = pd.DataFrame()
    assert participant_retention_summary(empty).empty
    assert cohort_retention_summary(empty).empty
    assert stage_retention_summary(empty).empty


def test_empty_signal_returns_an_empty_diagnostic_table_without_mask_error():
    signal = HRSignal([], [])
    frame, report, windows = evaluate_signal_windows(
        signal,
        patient_id="S001",
        labels=PSGLabels.from_intervals([]),
        quality_config=QualityConfig(),
        window_config=WindowConfig(
            duration_seconds=30,
            allowed_stages=ELIGIBLE_STAGES,
            incomplete_policy="reject",
        ),
        config_id="empty",
    )
    assert frame.empty
    assert windows == ()
    assert all(result.status.value == "skipped" for result in report.results)


def test_participants_with_no_eligible_windows_remain_in_summary():
    windows = pd.DataFrame([{
        "config_id": "c1", "patient_id": "S001", "signal": "EDA",
        "stage_eligible": False, "signal_rejected": False,
        "window_id": 0, "ahi": None, "ahi_binary": None,
        "ahi_three_category": None, "hypertension_status": "unknown",
        "rejection_reasons": '["stage_not_allowed"]',
    }])
    summary = participant_retention_summary(windows)
    assert len(summary) == 1
    assert summary.loc[0, "eligible_windows"] == 0
    assert summary.loc[0, "rejected_windows"] == 0
    assert pd.isna(summary.loc[0, "rejected_percentage"])


def test_one_signal_failure_does_not_invalidate_other_signal_windows():
    rows = pd.DataFrame([
        {
            "config_id": "c1", "patient_id": "S001", "window_id": 0,
            "start_s": 0.0, "end_s": 30.0, "stage_eligible": True,
            "signal": "BVP", "signal_rejected": True, "combined_rejected": True,
        },
        {
            "config_id": "c1", "patient_id": "S001", "window_id": 0,
            "start_s": 0.0, "end_s": 30.0, "stage_eligible": True,
            "signal": "EDA", "signal_rejected": False, "combined_rejected": False,
        },
    ])
    result = combine_signal_rejections(rows)
    assert result["signal_rejected"].tolist() == [True, False]
    assert result["combined_rejected"].tolist() == [False, False]


def test_cohort_export_resumes_only_matching_source_and_configuration(tmp_path):
    metadata_path = tmp_path / "participant_info.csv"
    metadata_path.write_text(
        "SID,AHI,MEDICAL_HISTORY\nS001,15,hypertension\n", encoding="utf-8"
    )
    recording_dir = tmp_path / "data_64Hz"
    recording_dir.mkdir()
    source_path = recording_dir / "S001_whole_df.csv"
    source = pd.DataFrame({
        "TIMESTAMP": np.arange(128, dtype=float) / 64,
        "HR": np.full(128, 60.0),
        "Sleep_Stage": ["N2"] * 128,
    })
    source.to_csv(source_path, index=False)
    repository = PatientRepository(DataConfig(
        dataset_dir=tmp_path,
        participant_info_path=metadata_path,
        recording_dir=recording_dir,
    ))
    quality = QualityConfig(
        enabled_checks=frozenset({"missing_values", "timestamp_integrity"}),
        exclusionary_checks=frozenset({"missing_values", "timestamp_integrity"}),
    )
    windows = WindowConfig(
        duration_seconds=1,
        start_seconds=0,
        end_seconds=2,
        minimum_valid_coverage=1.0,
        allowed_stages=ELIGIBLE_STAGES,
        stage_assignment_policy="single_stage",
        incomplete_policy="reject",
    )
    output = tmp_path / "qc" / "config"
    configuration = {
        "quality_config": quality,
        "window_config": windows,
        "active_rejection_checks": {"HR": []},
        "included_stages": sorted(ELIGIBLE_STAGES),
        "signals": ["HR"],
        "binary_ahi_threshold": 15.0,
        "ahi_lower_threshold": 5.0,
        "ahi_upper_threshold": 15.0,
    }

    first, patient_summary, _ = process_qc_cohort(
        repository, ["S001"], signal_names=["HR"], quality_config=quality,
        window_config=windows, output_dir=output, configuration=configuration,
        active_rejection_checks={"HR": ()},
    )
    assert len(first) == 2
    assert patient_summary.loc[0, "eligible_windows"] == 2
    manifest_path = output / "windows" / "S001.manifest.json"
    original_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert original_manifest["source_sha256"] == file_sha256(source_path)
    resumed, _, _ = process_qc_cohort(
        repository, ["S001"], signal_names=["HR"], quality_config=quality,
        window_config=windows, output_dir=output, configuration=configuration,
        active_rejection_checks={"HR": ()},
    )
    normalize_missing = lambda frame: frame.astype(object).where(frame.notna(), None)
    pd.testing.assert_frame_equal(
        normalize_missing(resumed), normalize_missing(first), check_dtype=False
    )
    assert json.loads(manifest_path.read_text(encoding="utf-8")) == original_manifest

    changed_configuration = {**configuration, "binary_ahi_threshold": 14.0}
    with pytest.raises(FileExistsError):
        process_qc_cohort(
            repository, ["S001"], signal_names=["HR"], quality_config=quality,
            window_config=windows, output_dir=output,
            configuration=changed_configuration,
            active_rejection_checks={"HR": ()},
            binary_ahi_threshold=14.0,
        )
    assert json.loads(manifest_path.read_text(encoding="utf-8")) == original_manifest

    updated_output = tmp_path / "qc" / "config-ahi14"
    process_qc_cohort(
        repository, ["S001"], signal_names=["HR"], quality_config=quality,
        window_config=windows, output_dir=updated_output,
        configuration=changed_configuration,
        active_rejection_checks={"HR": ()},
        binary_ahi_threshold=14.0,
    )
    updated_manifest_path = updated_output / "windows" / "S001.manifest.json"
    changed_config_manifest = json.loads(updated_manifest_path.read_text(encoding="utf-8"))
    assert changed_config_manifest["configuration_sha256"] != original_manifest["configuration_sha256"]

    source.loc[10, "HR"] = 61.0
    source.to_csv(source_path, index=False)
    with pytest.raises(FileExistsError):
        process_qc_cohort(
            repository, ["S001"], signal_names=["HR"], quality_config=quality,
            window_config=windows, output_dir=updated_output,
            configuration=changed_configuration,
            active_rejection_checks={"HR": ()},
            binary_ahi_threshold=14.0,
        )
    process_qc_cohort(
        repository, ["S001"], signal_names=["HR"], quality_config=quality,
        window_config=windows, output_dir=updated_output,
        configuration=changed_configuration,
        active_rejection_checks={"HR": ()},
        binary_ahi_threshold=14.0, overwrite_mismatched=True,
    )
    updated_manifest = json.loads(updated_manifest_path.read_text(encoding="utf-8"))
    assert updated_manifest["source_sha256"] == file_sha256(source_path)
    assert updated_manifest["source_sha256"] != changed_config_manifest["source_sha256"]

    metadata_path.write_text(
        "SID,AHI,MEDICAL_HISTORY\nS001,16,no hypertension\n", encoding="utf-8"
    )
    with pytest.raises(FileExistsError):
        process_qc_cohort(
            repository, ["S001"], signal_names=["HR"], quality_config=quality,
            window_config=windows, output_dir=updated_output,
            configuration=changed_configuration,
            active_rejection_checks={"HR": ()},
            binary_ahi_threshold=14.0,
        )
    metadata_refreshed, _, _ = process_qc_cohort(
        repository, ["S001"], signal_names=["HR"], quality_config=quality,
        window_config=windows, output_dir=updated_output,
        configuration=changed_configuration,
        active_rejection_checks={"HR": ()},
        binary_ahi_threshold=14.0, overwrite_mismatched=True,
    )
    updated_metadata_manifest = json.loads(updated_manifest_path.read_text(encoding="utf-8"))
    assert updated_metadata_manifest["participant_info_sha256"] == file_sha256(metadata_path)
    assert updated_metadata_manifest["participant_info_sha256"] != updated_manifest["participant_info_sha256"]
    assert set(metadata_refreshed["hypertension_status"]) == {"not_reported"}
    assert set(metadata_refreshed["ahi"]) == {16.0}
