"""Discover local recordings and resolve participant metadata."""

import csv
from dataclasses import replace
from math import isfinite
from pathlib import Path

from src.config import DataConfig, PSGConfig
from src.io.csv_loader import CSVRecordingLoader
from src.models.patient import Patient
from src.models.patient_info import PatientInfo
from src.models.psg_labels import PSGLabels
from src.models.recording import NightRecording


def _read_participants(path: Path) -> dict[str, PatientInfo]:
    participants = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        fields = reader.fieldnames or []
        if "SID" not in fields or len(fields) != len(set(fields)):
            raise ValueError(f"{path}: expected unique participant columns including SID")
        age_field = next((name for name in ("AGE", "Age") if name in fields), "AGE")
        sex_field = next((name for name in ("GENDER", "GEDNER") if name in fields), "GENDER")
        mapped = {
            "SID", age_field, sex_field, "BMI", "AHI", "OAHI", "MEDICAL_HISTORY", "Sleep_Disorders",
        }
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"{path}: malformed participant row {reader.line_num}")
            patient_id = row["SID"].strip()
            if not patient_id or patient_id in participants:
                raise ValueError(f"{path}: missing or duplicate SID on row {reader.line_num}")
            try:
                participants[patient_id] = PatientInfo(
                    patient_id=patient_id, age=_numeric(row.get(age_field)), sex=_optional(row.get(sex_field)),
                    bmi=_numeric(row.get("BMI")), ahi=_numeric(row.get("AHI")), oahi=_numeric(row.get("OAHI")),
                    medical_history=_optional(row.get("MEDICAL_HISTORY")),
                    sleep_disorders=_optional(row.get("Sleep_Disorders")),
                    additional_metadata={name: _optional(value) for name, value in row.items() if name not in mapped},
                )
            except ValueError as exc:
                raise ValueError(
                    f"{path}: invalid participant metadata on row {reader.line_num}: {exc}"
                ) from exc
    return participants


def _optional(value: str | None) -> str | None:
    return value if value is not None and value.strip() else None


def _numeric(value: str | None) -> float | None:
    value = _optional(value)
    if value is None or value.strip().lower() in {"na", "n/a", "nan", "null"}:
        return None
    number = float(value)
    if not isfinite(number):
        raise ValueError("Expected a finite clinical value")
    return number


class PatientRepository:
    def __init__(self, config: DataConfig | None = None, psg_config: PSGConfig | None = None) -> None:
        self.config = config if config is not None else DataConfig()
        self.psg_config = psg_config if psg_config is not None else PSGConfig()
        root = Path(self.config.dataset_dir)
        self.recording_dir = Path(self.config.recording_dir or root / "data_64Hz")
        self._participants = _read_participants(
            Path(self.config.participant_info_path or root / "participant_info.csv")
        )

    def get_patient_ids(self) -> tuple[str, ...]:
        """List metadata IDs with a matching recording, without opening recordings."""
        if not self.recording_dir.is_dir():
            raise FileNotFoundError(self.recording_dir)
        suffix = self.config.recording_suffix
        return tuple(sorted(
            path.name.removesuffix(suffix) for path in self.recording_dir.iterdir()
            if path.name.endswith(suffix) and path.name.removesuffix(suffix) in self._participants
            and path.is_file()
        ))

    def get_patient(
        self, patient_id: str, *, psg_labels: PSGLabels | None = None
    ) -> Patient:
        if patient_id not in self._participants:
            raise KeyError(f"Unknown participant: {patient_id}")
        filename = patient_id + self.config.recording_suffix
        if Path(filename).name != filename:
            raise ValueError("Participant ID must not contain a path")
        loader = CSVRecordingLoader(self.recording_dir / filename, self.config.chunk_size)
        config = self.psg_config
        if patient_id in self.config.epoch_origins:
            config = replace(config, epoch_origin_seconds=self.config.epoch_origins[patient_id])
        return Patient(
            info=self._participants[patient_id],
            recording=NightRecording(
                patient_id, patient_id, loader, storage_sampling_rate=self.config.storage_sampling_rate,
                psg_config=config if psg_labels is None else psg_labels.config,
                psg_labels=psg_labels,
            ),
        )
