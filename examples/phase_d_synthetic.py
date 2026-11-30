"""Runnable Phase D example that creates and removes a synthetic recording."""

import csv
import tempfile
from pathlib import Path

import numpy as np

from src.config import (
    DataConfig, FeatureConfig, PreprocessingConfig, PSGConfig, QualityConfig, WindowConfig,
)
from src.features import FeatureAggregator
from src.io.patient_repository import PatientRepository
from src.processing import SignalPreprocessor, WindowGenerator
from src.quality import QualityController


def main() -> None:
    sampling_rate = 64
    timestamps = np.arange(120 * sampling_rate, dtype=float) / sampling_rate
    second = np.arange(120)
    hr = np.repeat(60 + 5 * np.sin(second / 12), sampling_rate)
    eda = np.repeat(2 + 0.1 * np.sin(np.arange(480) / 20), 16)
    temperature = np.repeat(32 + 0.2 * np.sin(np.arange(480) / 120), 16)
    acc_x = np.repeat(12 * np.sin(np.arange(3840) / 40), 2)
    acc_y = np.repeat(8 * np.cos(np.arange(3840) / 50), 2)
    acc_z = np.repeat(64 + 2 * np.sin(np.arange(3840) / 60), 2)
    bvp = np.sin(2 * np.pi * 1.2 * timestamps)
    stages = np.repeat(np.array(["N1", "N2", "N3", "R"]), 30 * sampling_rate)

    with tempfile.TemporaryDirectory(prefix="dreamt-phase-d-") as directory:
        root = Path(directory)
        metadata_path = root / "participants.csv"
        metadata_path.write_text("SID,Age,GEDNER,AHI\nsynthetic,45,F,12\n", encoding="utf-8")
        recording_dir = root / "recordings"
        recording_dir.mkdir()
        recording_path = recording_dir / "synthetic_whole_df.csv"
        with recording_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow([
                "TIMESTAMP", "BVP", "HR", "EDA", "TEMP", "ACC_X", "ACC_Y",
                "ACC_Z", "Sleep_Stage",
            ])
            writer.writerows(zip(
                timestamps, bvp, hr, eda, temperature, acc_x, acc_y, acc_z, stages,
            ))

        data_config = DataConfig(
            dataset_dir=root,
            participant_info_path=metadata_path,
            recording_dir=recording_dir,
            recording_suffix="_whole_df.csv",
        )
        psg_config = PSGConfig(epoch_origin_seconds=0)
        patient = PatientRepository(data_config, psg_config).get_patient("synthetic")
        recording = patient.recording
        signals = recording.get_signals(["BVP", "HR", "EDA", "TEMP", "ACC"])

        qc = QualityController(config=QualityConfig(
            enabled_checks=frozenset({"missing_values", "timestamp_integrity"}),
            exclusionary_checks=frozenset({"missing_values", "timestamp_integrity"}),
        ))
        reports = {name: qc.run(signal) for name, signal in signals.items()}
        selected_stages = frozenset({"N1", "N2", "N3", "R"})
        preprocessor = SignalPreprocessor(PreprocessingConfig(
            selected_stages=selected_stages,
            exclusionary_checks=frozenset({"missing_values", "timestamp_integrity"}),
        ))
        labels = recording.psg_labels
        processed = {
            name: preprocessor.process(
                signal, qc_report=reports[name], psg_labels=labels,
            )
            for name, signal in signals.items()
        }
        windows = WindowGenerator(WindowConfig(
            duration_seconds=60,
            overlap_seconds=30,
            minimum_valid_coverage=0.8,
            stage_assignment_policy="mixed_stage",
            allowed_stages=selected_stages,
        )).generate_many(
            processed,
            psg_labels=labels,
            patient_id=patient.info.patient_id,
            recording_id=recording.recording_id,
        )
        features = FeatureAggregator(FeatureConfig(
            enabled_signals=frozenset({"BVP", "HR", "EDA", "TEMP", "ACC"}),
            enabled_extractors=frozenset({"statistical", "acc"}),
            statistics=("mean", "median", "std", "iqr"),
            minimum_valid_observations=2,
            minimum_valid_coverage=0.8,
        )).aggregate_recording(
            processed,
            patient_id=patient.info.patient_id,
            recording_id=recording.recording_id,
            psg_labels=labels,
            windows=windows,
        )

        print(features.window_features[[
            "patient_id", "window_start", "window_end", "stage",
            "signal_name", "extractor_name", "status", "valid_observations",
        ]].head().to_string(index=False))
        print(features.patient_features[[
            "patient_id", "HR_mean_sleep", "HR_mean_rem",
            "EDA_median_nrem", "TEMP_iqr_sleep", "ACC_magnitude_mean_rem",
        ]].to_string(index=False))


if __name__ == "__main__":
    main()
