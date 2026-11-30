import json
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.models.signals import BVPSignal
from src.prv import (
    BVPContinuousSegment,
    BVPContinuousSegmentBuilder,
    BVPPeakDetector,
    PPIQualityConfig,
    PPIQualityController,
    PRVFeatureExtractor,
    PRVPatientAggregator,
    PRVWindow,
    PRVWindowConfig,
    PRVWindowGenerator,
    PeakDetectionConfig,
    merge_prv_patient_features,
    process_prv_cohort,
    save_prv_configuration,
)
from src.prv.aggregation import PRV_FEATURE_COLUMNS
from src.quality.calibration import file_sha256
from src.io.patient_repository import PatientRepository


def _segment(
    *,
    participant_id="S001",
    segment_id="S001-seg-0",
    start=0.0,
    duration=10.0,
    rate=1.0,
    values=None,
):
    count = int(round(duration * rate))
    timestamps = start + np.arange(count, dtype=float) / rate
    samples = np.ones(count, dtype=float) if values is None else np.asarray(values, dtype=float)
    return BVPContinuousSegment(
        participant_id=participant_id,
        segment_id=segment_id,
        start_s=start,
        end_s=start + duration,
        timestamps=timestamps,
        values=samples,
        source_indices=np.arange(count, dtype=np.int64),
        sampling_rate_hz=rate,
        qc_window_ids=("qc-0",),
        stages=("N2",),
    )


def _ppi_table(values, *, segment_id="S001-seg-0"):
    rows = []
    timestamp = 0.0
    for index, value in enumerate(values):
        next_timestamp = timestamp + value / 1000.0
        rows.append({
            "participant_id": "S001",
            "segment_id": segment_id,
            "ppi_id": f"ppi-{index}",
            "ppi_index": index,
            "start_peak_id": f"peak-{index}",
            "end_peak_id": f"peak-{index + 1}",
            "start_s": timestamp,
            "end_s": next_timestamp,
            "midpoint_s": (timestamp + next_timestamp) / 2,
            "ppi_ms": value,
        })
        timestamp = next_timestamp
    return pd.DataFrame(rows)


def _accepted_window(ppi_count):
    return PRVWindow(
        participant_id="S001",
        segment_id="S001-seg-0",
        window_id="window-0",
        window_index=0,
        start_s=0.0,
        end_s=max(300.0, ppi_count * 2.0),
        eligible=True,
    )


def test_segment_builder_joins_only_adjacent_accepted_stage_eligible_windows():
    rate = 64.0
    timestamps = np.arange(120 * 64, dtype=float) / rate
    signal = BVPSignal(timestamps, np.ones_like(timestamps), storage_sampling_rate=rate)
    windows = pd.DataFrame([
        {
            "patient_id": "S001", "signal": "BVP", "window_id": index,
            "start_s": index * 30.0, "end_s": (index + 1) * 30.0,
            "stage_eligible": stage_eligible, "signal_accepted": accepted,
            "stage": stage,
        }
        for index, (stage_eligible, accepted, stage) in enumerate([
            (True, True, "N2"),
            (True, True, "N2"),
            (True, False, "W"),
            (False, True, "Unknown"),
        ])
    ])

    segments = BVPContinuousSegmentBuilder().build(
        signal, windows, participant_id="S001"
    )

    assert len(segments) == 1
    assert segments[0].duration_seconds == pytest.approx(60)
    assert segments[0].qc_window_ids == ("0", "1")
    assert segments[0].n_samples == 60 * 64


def test_segment_builder_splits_on_timestamp_gaps():
    rate = 64.0
    timestamps = np.arange(90 * 64, dtype=float) / rate
    timestamps[45 * 64:] += 1.0
    signal = BVPSignal(timestamps, np.ones_like(timestamps), storage_sampling_rate=rate)
    windows = pd.DataFrame([
        {
            "patient_id": "S001", "signal": "BVP", "window_id": index,
            "start_s": index * 30.0, "end_s": (index + 1) * 30.0,
            "stage_eligible": True, "signal_accepted": True, "stage": "N2",
        }
        for index in range(3)
    ])

    segments = BVPContinuousSegmentBuilder().build(
        signal, windows, participant_id="S001"
    )

    assert [segment.n_samples for segment in segments] == [45 * 64, 44 * 64]
    assert segments[0].end_s < segments[1].start_s


def test_segment_builder_allows_rejected_incomplete_trailing_qc_window():
    rate = 64.0
    timestamps = np.arange(45 * 64, dtype=float) / rate
    signal = BVPSignal(timestamps, np.ones_like(timestamps), storage_sampling_rate=rate)
    windows = pd.DataFrame([
        {
            "patient_id": "S001", "signal": "BVP", "window_id": "full",
            "start_s": 0.0, "end_s": 30.0, "stage_eligible": True,
            "signal_accepted": True, "incomplete": False, "stage": "N2",
        },
        {
            "patient_id": "S001", "signal": "BVP", "window_id": "tail",
            "start_s": 30.0, "end_s": 45.0, "stage_eligible": True,
            "signal_accepted": False, "incomplete": True, "stage": "N2",
        },
    ])

    segments = BVPContinuousSegmentBuilder().build(
        signal, windows, participant_id="S001"
    )

    assert len(segments) == 1
    assert segments[0].qc_window_ids == ("full",)
    assert segments[0].duration_seconds == pytest.approx(30.0)


def test_segment_builder_keeps_full_length_incomplete_windows_as_gaps():
    rate = 64.0
    timestamps = np.arange(90 * 64, dtype=float) / rate
    signal = BVPSignal(timestamps, np.ones_like(timestamps), storage_sampling_rate=rate)
    windows = pd.DataFrame([
        {
            "patient_id": "S001", "signal": "BVP", "window_id": index,
            "start_s": index * 30.0, "end_s": (index + 1) * 30.0,
            "stage_eligible": True, "signal_accepted": index != 1,
            "incomplete": index == 1, "stage": "N2",
        }
        for index in range(3)
    ])

    segments = BVPContinuousSegmentBuilder().build(
        signal, windows, participant_id="S001"
    )

    assert len(segments) == 2
    assert [segment.qc_window_ids for segment in segments] == [("0",), ("2",)]


def test_neurokit_detector_uses_metadata_rate_and_maps_sample_indices(monkeypatch):
    calls = {}

    def clean(values, *, sampling_rate, method):
        calls["clean"] = (sampling_rate, method)
        return values

    def peaks(values, *, sampling_rate, method, correct_artifacts):
        calls["peaks"] = (sampling_rate, method, correct_artifacts)
        return pd.DataFrame(), {"PPG_Peaks": np.array([64, 128, 256])}

    monkeypatch.setitem(
        sys.modules, "neurokit2",
        SimpleNamespace(ppg_clean=clean, ppg_peaks=peaks),
    )
    segment = _segment(duration=10.0, rate=64.0)

    result = BVPPeakDetector(PeakDetectionConfig()).detect(segment)

    assert calls == {
        "clean": (64.0, "elgendi"),
        "peaks": (64.0, "elgendi", False),
    }
    assert result.peak_table["source_sample_index"].tolist() == [64, 128, 256]
    assert result.ppi_table["ppi_ms"].tolist() == [1000.0, 2000.0]
    assert result.ppi_table["midpoint_s"].tolist() == [1.5, 3.0]


def test_prv_windows_are_nonoverlapping_300_seconds_and_tail_is_unavailable():
    windows = PRVWindowGenerator().generate(
        _segment(start=100.0, duration=605.0, rate=1.0)
    )

    assert len(windows) == 3
    assert [(window.start_s, window.end_s, window.eligible) for window in windows] == [
        (100.0, 400.0, True),
        (400.0, 700.0, True),
        (700.0, 705.0, False),
    ]
    assert windows[2].unavailable_reason == "trailing_segment_shorter_than_prv_window"


def test_ppi_midpoint_at_boundary_is_assigned_once_to_next_window():
    windows = (
        PRVWindow("S001", "seg", "first", 0, 0.0, 300.0, True),
        PRVWindow("S001", "seg", "second", 1, 300.0, 600.0, True),
    )
    ppis = pd.DataFrame([{
        "participant_id": "S001", "segment_id": "seg", "ppi_id": "p0",
        "ppi_index": 0, "midpoint_s": 300.0,
    }])

    assigned = PRVWindowGenerator.assign_intervals(ppis, windows)

    assert assigned["assigned_window_id"].tolist() == ["second"]


def test_ppi_qc_flags_neighbors_and_each_suspicious_policy_is_distinct():
    ppis = _ppi_table([800.0, 1100.0, 1100.0, 1100.0])
    configs = {
        name: PPIQualityConfig(
            relative_change_fraction=0.25,
            minimum_valid_intervals=1,
            maximum_suspicious_or_invalid_fraction=1.0,
            minimum_rmssd_pairs=1,
            suspicious_policy=name,
        )
        for name in (
            "sdnn_include_rmssd_skip", "exclude_both_features", "include_both",
        )
    }
    results = {}
    for policy, config in configs.items():
        controller = PPIQualityController(config)
        assessed = controller.assess(ppis)
        assert assessed["quality_status"].tolist() == [
            "suspicious", "suspicious", "valid", "valid",
        ]
        window = _accepted_window(len(ppis))
        assigned = assessed.assign(assigned_window_id=window.window_id)
        quality = controller.evaluate_window(window, assigned)
        assert quality["window_accepted"]
        results[policy] = PRVFeatureExtractor(config).extract(quality, assigned)

    assert results["sdnn_include_rmssd_skip"]["sdnn_ms"] > 0
    assert results["sdnn_include_rmssd_skip"]["rmssd_ms"] == pytest.approx(0)
    assert results["exclude_both_features"]["sdnn_ms"] == pytest.approx(0)
    assert results["exclude_both_features"]["rmssd_ms"] == pytest.approx(0)
    assert results["include_both"]["rmssd_ms"] == pytest.approx(np.sqrt(30000))


def test_rmssd_does_not_bridge_invalid_ppi():
    ppis = _ppi_table([800.0, 300.0, 1000.0, 1100.0, 1200.0])
    config = PPIQualityConfig(
        minimum_ppi_ms=500.0,
        maximum_ppi_ms=2000.0,
        relative_change_fraction=None,
        minimum_valid_intervals=1,
        maximum_suspicious_or_invalid_fraction=1.0,
        minimum_rmssd_pairs=1,
    )
    controller = PPIQualityController(config)
    assessed = controller.assess(ppis)
    window = _accepted_window(len(ppis))
    assigned = assessed.assign(assigned_window_id=window.window_id)

    quality = controller.evaluate_window(window, assigned)
    features = PRVFeatureExtractor(config).extract(quality, assigned)

    assert assessed.loc[1, "quality_status"] == "invalid"
    assert features["rmssd_ms"] == pytest.approx(100.0)


def test_patient_aggregation_and_feature_merge_preserve_rows():
    windows = pd.DataFrame([
        {
            "participant_id": "S001", "window_id": "w0", "eligible": True,
            "window_accepted": True, "rmssd_ms": 10.0, "sdnn_ms": 20.0,
            "rmssd_reason": None, "sdnn_reason": None,
        },
        {
            "participant_id": "S001", "window_id": "w1", "eligible": True,
            "window_accepted": True, "rmssd_ms": 30.0, "sdnn_ms": 40.0,
            "rmssd_reason": None, "sdnn_reason": None,
        },
    ])
    aggregation = PRVPatientAggregator().aggregate(
        ["S001", "S002"],
        windows,
        pd.DataFrame(columns=["participant_id", "quality_status"]),
        pd.DataFrame(columns=["participant_id"]),
    )
    assert aggregation.features.loc[0, "bvp_prv_rmssd_median_ms"] == 20.0
    assert aggregation.features.loc[1, list(PRV_FEATURE_COLUMNS)].isna().all()
    assert aggregation.diagnostics.loc[1, "eligible_prv_windows"] == 0

    patients = pd.DataFrame({"patient_id": ["S001", "S002"], "age": [30, 40]})
    merged = merge_prv_patient_features(patients, aggregation.features)
    assert merged["patient_id"].tolist() == ["S001", "S002"]
    assert merged.loc[0, "bvp_prv_sdnn_median_ms"] == 30.0
    assert pd.isna(merged.loc[1, "bvp_prv_sdnn_median_ms"])


def test_prv_cohort_reuses_cache_and_refuses_stale_saved_qc(synthetic_data, tmp_path, monkeypatch):
    data_config, recording_path = synthetic_data
    repository = PatientRepository(data_config)
    qc_root = tmp_path / "qc" / "final" / "qc-test"
    (qc_root / "windows").mkdir(parents=True)
    qc_configuration = {
        "config_id": "qc-test",
        "signals": ["BVP"],
        "window_config": {"duration_seconds": 30.0, "step_seconds": 30.0},
    }
    (qc_root / "configuration.json").write_text(
        json.dumps(qc_configuration), encoding="utf-8"
    )
    qc_windows = pd.DataFrame([{
        "config_id": "qc-test",
        "patient_id": "synthetic",
        "signal": "BVP",
        "window_id": 0,
        "start_s": 0.0,
        "end_s": 30.0,
        "stage_eligible": True,
        "signal_accepted": True,
        "incomplete": False,
        "stage": "N2",
    }])
    windows_path = qc_root / "windows" / "synthetic.csv"
    qc_windows.to_csv(windows_path, index=False)
    participant_info_path = data_config.participant_info_path
    manifest_path = qc_root / "windows" / "synthetic.manifest.json"
    manifest_path.write_text(json.dumps({
        "patient_id": "synthetic",
        "config_id": "qc-test",
        "source_sha256": file_sha256(recording_path),
        "participant_info_sha256": file_sha256(participant_info_path),
    }), encoding="utf-8")
    original_qc_bytes = windows_path.read_bytes()
    output_root = tmp_path / "prv"

    first = process_prv_cohort(
        repository, ["synthetic"], saved_bvp_qc_dir=qc_root,
        output_root=output_root,
    )
    assert first.windows.empty or not first.windows["eligible"].any()
    assert windows_path.read_bytes() == original_qc_bytes
    config_id, config_path = save_prv_configuration(qc_root, output_root)
    assert config_id == first.config_id
    assert config_path.is_file()

    def unexpected_rebuild(*args, **kwargs):
        raise AssertionError("A valid PRV cache should not rebuild signal segments")

    with monkeypatch.context() as patch:
        patch.setattr(BVPContinuousSegmentBuilder, "build", unexpected_rebuild)
        resumed = process_prv_cohort(
            repository, ["synthetic"], saved_bvp_qc_dir=qc_root,
            output_root=output_root,
        )
    pd.testing.assert_frame_equal(resumed.windows, first.windows)

    qc_windows.loc[0, "stage_eligible"] = False
    qc_windows.to_csv(windows_path, index=False)
    with pytest.raises(FileExistsError, match="stale or incomplete"):
        process_prv_cohort(
            repository, ["synthetic"], saved_bvp_qc_dir=qc_root,
            output_root=output_root,
        )
    refreshed = process_prv_cohort(
        repository, ["synthetic"], saved_bvp_qc_dir=qc_root,
        output_root=output_root, overwrite_mismatched=True,
    )
    assert refreshed.segments.empty
