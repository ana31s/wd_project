"""Synthetic pulse waveforms, amplitude series, and saved-artifact integration."""

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.config import ELIGIBLE_STAGES
from src.io.patient_repository import PatientRepository
from src.models.signals import BVPSignal
from src.prv.analysis import PEAK_COLUMNS, BVPPeakDetector
from src.prv.pipeline import load_saved_bvp_qc_windows, save_prv_configuration
from src.prv.segments import BVPContinuousSegment, BVPContinuousSegmentBuilder
from src.pwa.analysis import (
    AmplitudeQCConfig, DropDetectionConfig, PWAConfig, PWA_FEATURE_COLUMNS,
    detect_drops, measure_amplitudes, merge_pwa_patient_features, summarize_patient,
)
from src.pwa.pipeline import PWAPipeline
from src.quality.calibration import file_sha256


def raw_pulses(amplitudes):
    peaks = []
    values = []
    for i, amplitude in enumerate(amplitudes):
        values.extend(np.interp(np.arange(64), [0, 32, 48, 63], [1, 0, amplitude, 1]))
        peaks.append(64 * i + 48)
    return np.array(values), np.array(peaks)


def peak_rows(segment, indices):
    return pd.DataFrame([
        (segment.participant_id, segment.segment_id, f"{segment.segment_id}:{i}", i,
         segment.source_indices[index], index, segment.timestamps[index], segment.values[index])
        for i, index in enumerate(indices)
    ], columns=PEAK_COLUMNS)


def beat_series(values, time=None, *, segment_id="segment", valid=True):
    return pd.DataFrame({
        "participant_id": "synthetic", "segment_id": segment_id,
        "peak_timestamp": np.arange(len(values), dtype=float) if time is None else time,
        "pulse_amplitude": values, "amplitude_valid": valid,
    })


def qc_row(i, *, accepted=True, stage="W", eligible=True):
    return {
        "config_id": "test-qc", "patient_id": "synthetic", "signal": "BVP",
        "window_id": i, "start_s": i * 30, "end_s": (i + 1) * 30,
        "stage": stage, "stage_composition": json.dumps({stage: 1.0}),
        "stage_eligible": eligible, "signal_accepted": accepted, "incomplete": False,
    }


def test_pairs_each_raw_peak_with_preceding_trough_and_keeps_low_beats():
    values, indices = raw_pulses([10, 1.5, 10, 80, 10])
    times = 4.25 + np.arange(len(values)) / 64
    segment = BVPContinuousSegment("synthetic", "segment", times[0], times[-1] + 1 / 64,
                                   times, values, np.arange(len(times)) + 17, 64, (), ())
    measured = measure_amplitudes(segment, peak_rows(segment, indices))
    np.testing.assert_array_equal(measured["peak_timestamp"], times[indices])
    np.testing.assert_array_equal(measured["trough_timestamp"], times[indices - 16])
    np.testing.assert_allclose(measured["pulse_amplitude"], [10, 1.5, 10, 80, 10])
    assert measured["amplitude_valid"].tolist() == [True, True, True, False, True]
    assert measured.loc[3, "amplitude_qc_reasons"] == "isolated_high_spike"
    with pytest.raises(ValueError, match="do not match"):
        measure_amplitudes(segment, peak_rows(segment, indices).assign(timestamp_s=0))


def test_missing_and_invalid_troughs_are_recorded():
    values = np.arange(64, dtype=float)
    times = np.arange(64) / 64
    segment = BVPContinuousSegment("synthetic", "segment", 0, 1, times, values,
                                   np.arange(64), 64, (), ())
    measured = measure_amplitudes(segment, peak_rows(segment, [2, 48]))
    assert measured["amplitude_qc_reasons"].tolist() == ["missing_trough", "implausible_trough"]
    assert measured["amplitude_valid"].tolist() == [False, False]
    assert pd.isna(measured.loc[0, "trough_timestamp"])
    flat = replace(segment, values=np.ones(64))
    measured = measure_amplitudes(flat, peak_rows(flat, [48]))
    assert measured.loc[0, "amplitude_qc_reasons"] == "nonpositive_or_nonfinite_amplitude"


def test_drop_depth_duration_and_baseline_hold():
    values = [10] * 10 + [6, 5, 4, 6, 6, 6, 6, 6] + [10] * 10
    config = DropDetectionConfig(baseline_window_s=5, minimum_baseline_beats=4)
    measured, events = detect_drops(beat_series(values), config)
    event = events.iloc[0]
    assert len(events) == 1
    assert (event.start_timestamp, event.end_timestamp, event.duration_s) == (10, 17, 7)
    assert event.number_of_beats == 8
    assert event.depth_pct == pytest.approx(60)
    assert measured.loc[10:17, "baseline_amplitude"].eq(10).all()
    _, rejected = detect_drops(beat_series(values), replace(config, maximum_duration_s=6))
    assert rejected.empty


def test_gap_and_invalid_amplitude_reset_candidate_and_exposure():
    values = [10] * 9 + [5] * 8 + [10] * 10
    time = np.arange(len(values), dtype=float)
    time[12:] += 10
    config = DropDetectionConfig(merge_gap_s=100, minimum_baseline_beats=4)
    recorded, events = detect_drops(beat_series(values, time), config)
    assert events.empty
    assert recorded.loc[12, "analyzable_seconds"] == 0
    valid = np.ones(len(values), dtype=bool)
    valid[12] = False
    measured, events = detect_drops(beat_series(values, valid=valid), config)
    assert events.empty
    assert measured.loc[12:13, "analyzable_seconds"].eq(0).all()


def test_no_merge_across_rejected_bvp_windows_or_missing_samples():
    values, indices = raw_pulses([10] * 24 + [5] * 6 + [10] * 30 + [10] * 10 + [5] * 6 + [10] * 14)
    values[85 * 64] = np.nan
    timestamps = np.arange(len(values)) / 64
    segments = BVPContinuousSegmentBuilder().build(
        BVPSignal(timestamps, values), pd.DataFrame([qc_row(0), qc_row(1, accepted=False), qc_row(2)]),
        participant_id="synthetic",
    )
    assert len(segments) == 3
    peaks = []
    for segment in segments:
        selected = indices[np.isin(indices, segment.source_indices)] - segment.source_indices[0]
        peaks.append(peak_rows(segment, selected))
    config = PWAConfig(drop=DropDetectionConfig(merge_gap_s=100))
    _, events = PWAPipeline.analyze(segments, pd.concat(peaks), config)
    assert len(events) == 2
    assert events["segment_id"].nunique() == 2
    assert events["start_timestamp"].tolist() == [24.75, 70.75]


def test_merge_within_analyzable_segment():
    values = [10] * 10 + [5] * 5 + [10] + [5] * 5 + [10] * 4
    _, events = detect_drops(beat_series(values), DropDetectionConfig(merge_gap_s=2))
    assert len(events) == 1
    assert events.iloc[0].duration_s == 10
    assert events.iloc[0].number_of_beats == 10
    _, separate = detect_drops(beat_series(values), DropDetectionConfig(merge_gap_s=1))
    assert len(separate) == 2


def test_patient_index_and_missingness():
    beats, events = detect_drops(beat_series([10] * 10 + [5] * 5 + [10] * 10))
    config = PWAConfig(minimum_analyzable_s=5)
    features, diagnostics = summarize_patient("synthetic", beats, events, 30, config)
    assert diagnostics["analyzable_duration_s"] == 16
    assert diagnostics["valid_continuous_segments"] == 1
    assert features[PWA_FEATURE_COLUMNS[0]] == pytest.approx(3600 / 16)
    assert features[PWA_FEATURE_COLUMNS[1]] == pytest.approx(50)
    assert features[PWA_FEATURE_COLUMNS[2]] == 4
    zero, _ = summarize_patient("synthetic", beats, events.iloc[:0], 30, config)
    assert zero[PWA_FEATURE_COLUMNS[0]] == 0
    assert pd.isna(zero[PWA_FEATURE_COLUMNS[1]]) and pd.isna(zero[PWA_FEATURE_COLUMNS[2]])
    insufficient, diagnostics = summarize_patient(
        "synthetic", beats, events, 30, replace(config, minimum_coverage_fraction=0.9)
    )
    assert diagnostics["status"] == "insufficient_coverage"
    assert all(pd.isna(insufficient[key]) for key in PWA_FEATURE_COLUMNS)
    joined = merge_pwa_patient_features(
        pd.DataFrame({"patient_id": ["other", "synthetic"]}), pd.DataFrame([features]),
    )
    assert joined["patient_id"].tolist() == ["other", "synthetic"]
    assert pd.isna(joined.loc[0, PWA_FEATURE_COLUMNS[0]])


def test_run_reuses_peaks_exports_and_keeps_failed_participants(synthetic_data, tmp_path, monkeypatch):
    config, path = synthetic_data
    config = replace(config, dataset_dir=tmp_path / "data")
    values, indices = raw_pulses([10] * 10 + [4] * 5 + [10] * 15)
    pd.DataFrame({"TIMESTAMP": np.arange(len(values)) / 64, "BVP": values}).to_csv(path, index=False)
    repository = PatientRepository(config)
    qc_dir = tmp_path / "qc" / "test-qc"
    (qc_dir / "windows").mkdir(parents=True)
    (qc_dir / "configuration.json").write_text(json.dumps({
        "config_id": "test-qc", "signals": ["BVP"], "included_stages": sorted(ELIGIBLE_STAGES),
        "window_config": {"duration_seconds": 30, "step_seconds": 30},
    }))
    patient_id = "synthetic"
    windows = pd.DataFrame([qc_row(0)])
    windows.to_csv(qc_dir / "windows" / f"{patient_id}.csv", index=False)
    (qc_dir / "windows" / f"{patient_id}.manifest.json").write_text(json.dumps({
        "patient_id": patient_id, "config_id": "test-qc", "source_sha256": file_sha256(path),
        "participant_info_sha256": file_sha256(config.participant_info_path),
    }))
    _, context = load_saved_bvp_qc_windows(
        qc_dir, patient_id, recording_path=path, participant_info_path=config.participant_info_path,
    )
    prv_id, prv_config_path = save_prv_configuration(qc_dir, tmp_path / "prv")
    prv_dir = prv_config_path.parent
    (prv_dir / "peaks").mkdir()
    (prv_dir / "manifests").mkdir()
    signal = repository.get_patient(patient_id).recording.get_signal("BVP")
    segment, = BVPContinuousSegmentBuilder().build(signal, windows, participant_id=patient_id)
    peak_file = prv_dir / "peaks" / f"{patient_id}.csv"
    peak_rows(segment, indices).to_csv(peak_file, index=False)
    peak_hash = file_sha256(peak_file)
    (prv_dir / "manifests" / f"{patient_id}.json").write_text(json.dumps({
        "participant_id": patient_id, "prv_config_id": prv_id,
        "source_sha256": context["source_sha256"],
        "participant_info_sha256": context["participant_info_sha256"],
        "source_qc_config_id": context["config_id"],
        "source_qc_configuration_sha256": context["configuration_sha256"],
        "source_qc_windows_sha256": context["windows_sha256"],
        "source_qc_manifest_sha256": context["manifest_sha256"],
        "output_sha256": {"peaks": peak_hash},
    }))

    def unexpected_detector(*args):
        pytest.fail("PWA should reuse the saved PRV peaks")

    monkeypatch.setattr(BVPPeakDetector, "detect", unexpected_detector)
    pipeline = PWAPipeline(repository, qc_dir, prv_dir)
    settings = PWAConfig(amplitude=AmplitudeQCConfig(), minimum_analyzable_s=5)
    comparison = pipeline.calibrate(
        [patient_id], {"Default": settings, "Strict": replace(settings, minimum_analyzable_s=300)},
        output_dir=tmp_path / "calibration",
    )
    assert comparison["status"].tolist() == ["ok", "insufficient_coverage"]
    root, features, diagnostics = pipeline.process_cohort(
        [patient_id, "unavailable"], settings, output_root=tmp_path / "final",
    )
    assert diagnostics["status"].tolist() == ["ok", "failed"]
    assert features.loc[0, PWA_FEATURE_COLUMNS[1]] == pytest.approx(60)
    assert pd.isna(features.loc[1, PWA_FEATURE_COLUMNS[0]])
    assert (root / "events" / f"{patient_id}.csv").is_file()
    assert (root / "beat_amplitudes" / f"{patient_id}.csv").is_file()
    assert json.loads((root / "input_manifest.json").read_text())["patients"][patient_id]["peak_source"] == "saved_prv"
    assert peak_hash == file_sha256(peak_file)
    peak_file.write_text("corrupt")
    with pytest.raises(ValueError, match="stale or corrupt"):
        pipeline.load_participant(patient_id)

    uncached_dir = tmp_path / "uncached" / prv_id
    uncached_dir.mkdir(parents=True)
    (uncached_dir / "config.json").write_bytes(prv_config_path.read_bytes())
    detected_segments = []

    def detect_once(detector, raw_segment):
        detected_segments.append(raw_segment.segment_id)
        assert detector.config == pipeline.detector.config
        return SimpleNamespace(peak_table=peak_rows(raw_segment, indices))

    monkeypatch.setattr(BVPPeakDetector, "detect", detect_once)
    uncached = PWAPipeline(repository, qc_dir, uncached_dir)
    alternative = uncached.calibrate(
        [patient_id], {"A": settings, "B": settings}, output_dir=tmp_path / "fallback-calibration",
    )
    assert detected_segments == [segment.segment_id]
    assert alternative["detected_drops"].tolist() == [1, 1]
    assert not (uncached_dir / "peaks").exists()
