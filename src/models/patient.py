"""Pair participant metadata with one overnight recording."""

from dataclasses import dataclass

from src.models.patient_info import PatientInfo
from src.models.recording import NightRecording


@dataclass
class Patient:
    info: PatientInfo
    recording: NightRecording

    def __post_init__(self) -> None:
        if self.info.patient_id != self.recording.patient_id:
            raise ValueError("Participant and recording IDs must match")
