"""Synthetic tests for pooled feature generation and its exported table contract."""

import hashlib
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src.config import ELIGIBLE_STAGES
from src.features.patient_generation import (
    GenerationConfig, HighValueConfig, WINDOW_COLUMNS, aggregate_windows,
    continuous_sample_durations, eligible_windows, general_qc_summary,
    generate_patient_features, high_value_feature, json_read, json_write,
    prv_diagnostics, pwa_diagnostics,
)
from src.io.patient_repository import PatientRepository
from src.prv.aggregation import PRV_FEATURE_COLUMNS
from src.pwa.analysis import PWA_FEATURE_COLUMNS
from src.quality.calibration import canonical_json, configuration_id, file_sha256


def test_threshold_weights_patients_equally_and_keeps_missing_rows():
    data = pd.DataFrame({
        "patient_id": ["a"] * 100 + ["b"] * 4 + ["c", "a", "b"],
        "signal": "HR", "status": ["extracted"] * 105 + ["skipped", "extracted"],
        "mean": [10] * 100 + [30] * 4 + [1_000, 1_000, np.nan],
    })
    settings = HighValueConfig("hr_high_hr_pct", "HR", "mean", minimum_windows=2)
    feature, metadata = high_value_feature(data, ["a", "b", "c", "d"], settings)
    assert metadata["patient_quantiles"] == {"a": 10, "b": 30, "c": None, "d": None}
    assert metadata["threshold"] == 20
    assert metadata["contributing_participants"] == 2
    assert feature[["a", "b"]].tolist() == [0, 100]
    assert feature[["c", "d"]].isna().all()
    ties, provenance = high_value_feature(data, ["a"], settings)
    assert provenance["threshold"] == 10
    assert ties["a"] == 0


def test_apply_pooled_window_statistics_to_signal_specific_values():
    rows = [
        {"patient_id": "a", "signal": "HR", "mean": mean, "status": "extracted"}
        for mean in (60, 70, 90, 100)
    ] + [
        {"patient_id": "a", "signal": "ACC", "magnitude_std": 2, "status": "extracted"},
        {"patient_id": "a", "signal": "HR", "mean": 500, "status": "skipped"},
    ]
    result, _ = aggregate_windows(pd.DataFrame(rows, columns=WINDOW_COLUMNS), ["a", "b"])
    assert result["hr_mean_median_eligible"].iloc[0] == 80
    assert result["hr_mean_iqr_eligible"].iloc[0] == 25
    assert result["acc_magnitude_std_median_eligible"].iloc[0] == 2
    assert result.iloc[1, 1:].isna().all()


def test_qc_stage_signal_and_duration_denominators():
    rows = pd.DataFrame({
        "signal": ["BVP", "BVP", "BVP", "BVP", "ACC"],
        "stage_eligible": [True, True, False, True, True],
        "stage_composition": ['{"N2":1}', '{"R":0.5,"W":0.5}', '{"P":1}', '{"Missing":1}', '{"W":1}'],
        "signal_accepted": [True, False, True, True, True],
        "start_s": [0, 60, 90, 120, 0],
        "end_s": [30, 90, 120, 150, 30],
    })
    eligible = eligible_windows(rows)
    assert eligible.index.tolist() == [0, 1, 4]
    measured = continuous_sample_durations(np.array([0, 1, 2, 4, 5, 6]),
                                           np.array([True, True, True, True, False, True]), 1)
    np.testing.assert_array_equal(measured, [3, 1, 1])
    qc = general_qc_summary(eligible, "BVP", measured)
    assert qc["bvp_general_qc_eligible_duration_s"] == 60
    assert qc["bvp_general_qc_accepted_duration_s"] == 30
    assert qc["bvp_general_qc_valid_sample_duration_s"] == 5
    assert qc["bvp_general_qc_accepted_pct"] == 50
    assert qc["bvp_general_qc_rejected_pct"] == 50
    assert qc["bvp_general_qc_continuous_segments"] == 3
    absent = general_qc_summary(eligible, "HR")
    assert np.isnan(absent["hr_general_qc_accepted_pct"])
    assert absent["hr_general_qc_reason"] == "no_eligible_windows"

    prv = prv_diagnostics({
        "accepted_prv_windows": 1, "rejected_prv_windows": 1, "eligible_prv_windows": 2,
        "detected_ppi": 100, "detected_peaks": 101, "invalid_ppi": 20, "suspicious_ppi": 30,
    }, 300, 1200)
    assert prv["prv_qc_accepted_pct"] == 50
    assert prv["prv_valid_ppi"] == 50
    assert prv["prv_analyzable_coverage_pct"] == 25
    pwa = pwa_diagnostics({
        "detected_pulses": 100, "eligible_bvp_duration_s": 1200, "analyzable_duration_s": 600,
        "valid_amplitudes": 80, "invalid_amplitudes": 20, "status": "ok", "detected_drops": 0,
    })
    assert pwa["pwa_valid_amplitude_pct"] == 80
    assert pwa["pwa_analyzable_coverage_pct"] == 50


def _configuration(root, name, payload):
    path = root / configuration_id(payload) / name
    json_write(path, {**payload, "config_id": path.parent.name})
    return path


def test_generation_joins_verified_artifacts_and_reuses_cache(synthetic_data, tmp_path, monkeypatch):
    data, source = synthetic_data
    repo = PatientRepository(replace(data, dataset_dir=tmp_path / "data"))
    second = source.with_name("no_recording_night.csv")
    second.write_bytes(source.read_bytes())
    runtime = {
        "quality_config": {}, "window_config": {"duration_seconds": 30, "step_seconds": 30},
        "active_rejection_checks": {}, "included_stages": sorted(ELIGIBLE_STAGES),
        "signals": ["BVP", "ACC", "HR", "EDA", "TEMP"], "binary_ahi_threshold": 15,
        "ahi_lower_threshold": 5, "ahi_upper_threshold": 15,
    }
    qc = _configuration(tmp_path / "qc", "configuration.json", runtime)
    prv = _configuration(tmp_path / "prv", "config.json", {
        "source_bvp_qc_config_id": qc.parent.name, "prv_window": {"duration_seconds": 300},
    })
    pwa = _configuration(tmp_path / "pwa", "config.json", {
        "source_bvp_qc_config_id": qc.parent.name, "source_prv_config_id": prv.parent.name,
        "source_bvp_qc_config_sha256": file_sha256(qc), "source_prv_config_sha256": file_sha256(prv),
    })
    qc_csv = qc.parent / "windows" / "synthetic.csv"
    qc_csv.parent.mkdir()
    pd.DataFrame([{
        "config_id": qc.parent.name, "patient_id": "synthetic", "signal": "BVP", "window_id": 1,
        "start_s": 0, "end_s": 30, "stage_composition": '{"W":1}', "stage_eligible": True,
        "signal_accepted": True,
    }]).to_csv(qc_csv, index=False)
    qc_manifest = qc_csv.with_suffix(".manifest.json")
    source_digests = {"source_sha256": file_sha256(source),
                      "participant_info_sha256": file_sha256(data.participant_info_path)}
    json_write(qc_manifest, {
        **source_digests, "config_id": qc.parent.name, "patient_id": "synthetic",
        "configuration_sha256": hashlib.sha256(canonical_json(
            {"configuration": runtime, "runtime": runtime}
        ).encode()).hexdigest(),
    })
    upstream = {
        **source_digests, "participant_id": "synthetic", "source_qc_windows_sha256": file_sha256(qc_csv),
        "source_qc_manifest_sha256": file_sha256(qc_manifest), "prv_config_id": prv.parent.name,
        "source_qc_configuration_sha256": file_sha256(qc), "source_qc_config_id": qc.parent.name,
    }
    prv_csv = prv.parent / "windows" / "synthetic.csv"
    prv_csv.parent.mkdir()
    pd.DataFrame([{"participant_id": "synthetic", "window_id": "w",
                   "window_accepted": True, "duration_s": 300}]).to_csv(prv_csv, index=False)
    json_write(prv.parent / "manifests" / "synthetic.json", {
        **upstream, "output_sha256": {"windows": file_sha256(prv_csv)},
    })
    json_write(pwa.parent / "input_manifest.json", {
        "patients": {"synthetic": {**upstream, "completed_configurations": ["final"]}},
    })
    pd.DataFrame([["synthetic", 17, 23]], columns=["patient_id", *PRV_FEATURE_COLUMNS]).to_csv(
        prv.parent / "patient_prv_features.csv", index=False)
    pd.DataFrame([["synthetic", 0, np.nan, np.nan]], columns=["patient_id", *PWA_FEATURE_COLUMNS]).to_csv(
        pwa.parent / "patient_pwa_features.csv", index=False)
    pd.DataFrame([{
        "patient_id": "synthetic", "accepted_prv_windows": 1, "rejected_prv_windows": 0,
        "eligible_prv_windows": 1, "detected_ppi": 99, "detected_peaks": 100,
        "invalid_ppi": 1, "suspicious_ppi": 0,
    }]).to_csv(prv.parent / "prv_qc_summary.csv", index=False)
    pd.DataFrame([{
        "patient_id": "synthetic", "detected_pulses": 100, "valid_amplitudes": 99,
        "invalid_amplitudes": 1, "eligible_bvp_duration_s": 30, "analyzable_duration_s": 15,
        "detected_drops": 0, "status": "ok",
    }]).to_csv(pwa.parent / "pwa_qc_summary.csv", index=False)
    import src.features.patient_generation as generation
    calls = []

    def extract(recording, patient_id, qc_rows, policy, feature_config):
        calls.append(patient_id)
        return pd.DataFrame([{"patient_id": patient_id, "signal": "HR", "mean": 70,
                              "status": "extracted"}], columns=WINDOW_COLUMNS), {"patient_id": patient_id}

    monkeypatch.setattr(generation, "extract_patient_windows", extract)
    settings = GenerationConfig(high_values=(HighValueConfig("hr_high_hr_pct", "HR", "mean", minimum_windows=1),))
    kwargs = dict(qc_dir=qc.parent, prv_dir=prv.parent, pwa_dir=pwa.parent, config=settings)
    table, qc_summary = generate_patient_features(repo, **kwargs, output_dir=tmp_path / "first")
    again, _ = generate_patient_features(repo, **kwargs, output_dir=tmp_path / "second")
    assert calls == ["synthetic"]
    pd.testing.assert_frame_equal(table, again)
    assert table.patient_id.is_unique
    saved_row = table.set_index("patient_id").loc["synthetic"]
    assert saved_row[PRV_FEATURE_COLUMNS[0]] == 17
    assert saved_row[PWA_FEATURE_COLUMNS[0]] == 0
    assert np.isnan(saved_row[PWA_FEATURE_COLUMNS[1]])
    assert table.set_index("patient_id").loc["no_recording", list(PRV_FEATURE_COLUMNS + PWA_FEATURE_COLUMNS)].isna().all()
    assert qc_summary.set_index("patient_id").loc["no_recording", "general_qc_reason"] == "missing_final_qc"
    first = json_read(tmp_path / "first" / "custom_thresholds.json")
    assert first == json_read(tmp_path / "second" / "custom_thresholds.json")
    assert first["features"]["hr_high_hr_pct"]["threshold"] == 70
    with pytest.raises(FileExistsError):
        generate_patient_features(repo, **kwargs, output_dir=tmp_path / "first")
    with pytest.raises(ValueError, match="unique"):
        generate_patient_features(repo, **kwargs, output_dir=tmp_path / "third",
                                  patient_ids=["synthetic", "synthetic"])


def test_exploration_retains_zeros_and_reports_pairwise_sizes(tmp_path):
    from src.visualization.patient_exploration import (
        missingness, pairwise_spearman, save_validation_report, validation_summary,
    )

    patients = pd.DataFrame({
        "positive": [0.0, 1.0, 2.0, 3.0],
        "negative": [5.0, 3.0, 1.0, np.nan],
        "presence": [0.0, 0.0, 0.0, 0.0],
        "ahi_binary": ["<15", "<15", ">=15", ">=15"],
    })
    features = ["positive", "negative", "presence"]
    assert missingness(patients, features).loc["presence", "missing_count"] == 0
    by_ahi = missingness(patients, features, "ahi_binary")
    assert by_ahi.loc[(">=15", "negative"), "missing_pct"] == 50
    _, pairs, strong = pairwise_spearman(patients, features)
    assert pairs.iloc[0]["pairwise_n"] == 3
    assert strong.iloc[0]["spearman_rho"] == pytest.approx(-1)
    report = validation_summary(patients, pd.DataFrame(index=patients.index), features,
                                strong, pd.DataFrame())
    assert report["constant_observed_features"] == ["presence"]
    destination = tmp_path / "report.json"
    save_validation_report(report, destination)
    assert json_read(destination)["complete_feature_rows"] == 3
    with pytest.raises(FileExistsError):
        save_validation_report(report, destination)
