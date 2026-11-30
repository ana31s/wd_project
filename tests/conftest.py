"""Synthetic DREAMT-shaped files for Phase A tests."""

import csv

import pytest

from src.config import DataConfig


@pytest.fixture
def synthetic_data(tmp_path):
    metadata = tmp_path / "participants.csv"
    metadata.write_text(
        "SID,Age,GEDNER,AHI,OAHI,MEDICAL_HISTORY,Mean_SaO2\n"
        'synthetic,36,F,15,4,"history, as entered",95\n'
        "no_recording,,,,,,\n",
        encoding="utf-8",
    )
    recording_dir = tmp_path / "recordings"
    recording_dir.mkdir()
    recording = recording_dir / "synthetic_night.csv"
    with recording.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "TIMESTAMP", "EDA", "BVP", "IBI", "HR", "ACC_Z", "ACC_Y", "ACC_X", "TEMP",
            "Sleep_Stage", "Hypopnea", "Multiple_Events", "Mixed_Apnea",
        ])
        for index, (time, stage) in enumerate([
            ("12.123456789012345", "P"), ("12.139081789012345", "W"),
            ("12.154706789012345", "N1"), ("12.170331789012345", "R"),
            ("12.185956789012345", "Missing"), ("13", "N2"),
        ]):
            writer.writerow([
                time, "" if index == 2 else index, 1, 820, 73, 3, 2, 1, 34,
                stage, int(index in (1, 2)), int(index == 2), 0,
            ])
    config = DataConfig(
        dataset_dir=tmp_path, participant_info_path=metadata, recording_dir=recording_dir,
        recording_suffix="_night.csv", chunk_size=2, epoch_origins={"synthetic": 12.5},
    )
    return config, recording
