"""A lightweight overnight recording with on-demand channel access."""

from collections.abc import Iterable
from typing import Mapping

from src.config import PSGConfig, STORAGE_SAMPLING_RATE
from src.io.csv_loader import CSVRecordingLoader, TIMESTAMP
from src.models.psg_labels import EventAnnotation, PSGLabels, RESPIRATORY_COLUMNS, StageInterval
from src.models.signals import (
    ACCSignal, BaseSignal, BVPSignal, EDASignal, HRSignal, IBISignal, TemperatureSignal,
)

SIGNAL_TYPES = (BVPSignal, EDASignal, TemperatureSignal, HRSignal, IBISignal, ACCSignal)


class NightRecording:
    def __init__(
        self,
        recording_id: str,
        patient_id: str,
        loader: CSVRecordingLoader,
        *,
        storage_sampling_rate: float = STORAGE_SAMPLING_RATE,
        psg_config: PSGConfig | None = None,
        psg_labels: PSGLabels | None = None,
        recording_metadata: Mapping[str, object] | None = None,
    ) -> None:
        self.recording_id = recording_id
        self.patient_id = patient_id
        self._loader = loader
        self._provided_psg_labels = psg_labels
        self._psg_labels = None
        self._respiratory_events: dict[str, EventAnnotation] | None = None
        self.storage_sampling_rate = storage_sampling_rate
        self.psg_config = psg_config if psg_config is not None else (
            psg_labels.config if psg_labels is not None else PSGConfig()
        )
        self.recording_metadata = dict(recording_metadata or {})
        self._signal_types = {
            cls.name: cls for cls in SIGNAL_TYPES if set(cls.columns) <= set(loader.columns)
        }
        if not self._signal_types and "Sleep_Stage" not in loader.columns:
            raise ValueError(f"{loader.path}: no supported signal or PSG columns")

    def get_available_signals(self) -> tuple[str, ...]:
        return tuple(self._signal_types)

    def get_signal(self, name: str) -> BaseSignal:
        return self.get_signals((name,))[name.upper()]

    def get_signal_interval(self, name: str, start: float, end: float) -> BaseSignal:
        return self.get_signals((name,), interval=(start, end))[name.upper()]

    def get_signals(
        self, names: Iterable[str], *, interval: tuple[float, float] | None = None
    ) -> dict[str, BaseSignal]:
        """Load several channels with one projected scan."""
        types = []
        for name in dict.fromkeys(name.upper() for name in names):
            if name not in self._signal_types:
                raise KeyError(f"{self.recording_id}: signal {name} is unavailable")
            types.append(self._signal_types[name])
        if not types:
            return {}
        rows = self._loader.read_columns(
            (column for cls in types for column in cls.columns), interval
        )
        timestamps = rows[TIMESTAMP].to_numpy(copy=True)
        timestamps.setflags(write=False)
        return {
            cls.name: cls(
                timestamps,
                rows[list(cls.columns)].to_numpy(copy=True)
                if cls.dimensions > 1 else rows[cls.columns[0]].to_numpy(copy=True),
                storage_sampling_rate=self.storage_sampling_rate,
                signal_id=f"{self.recording_id}:{cls.name}",
            )
            for cls in types
        }

    @property
    def psg_labels(self) -> PSGLabels:
        if self._provided_psg_labels is not None:
            return self._provided_psg_labels
        if self._psg_labels is None:
            rows = self._loader.read_columns(("Sleep_Stage",), text_columns=("Sleep_Stage",))
            self._psg_labels = PSGLabels(
                rows[TIMESTAMP].to_numpy(), rows["Sleep_Stage"].to_numpy(),
                storage_sampling_rate=self.storage_sampling_rate, config=self.psg_config,
            )
        return self._psg_labels

    @property
    def respiratory_events(self) -> dict[str, EventAnnotation]:
        if self._respiratory_events is not None:
            return self._respiratory_events
        names = [name for name in RESPIRATORY_COLUMNS if name in self._loader.columns]
        if not names:
            self._respiratory_events = {}
            return self._respiratory_events
        rows = self._loader.read_columns(names)
        timestamps = rows[TIMESTAMP].to_numpy(copy=True)
        timestamps.setflags(write=False)
        self._respiratory_events = {
            name: EventAnnotation(name, timestamps, rows[name].to_numpy(copy=True))
            for name in names
        }
        return self._respiratory_events

    def get_stage_intervals(self, stage: str, config: PSGConfig | None = None) -> tuple[StageInterval, ...]:
        return self.psg_labels.get_stage_intervals(stage, self.psg_config if config is None else config)

    def release(self) -> None:
        """Release materialized annotations; future access reloads them from the CSV."""
        self._psg_labels = None
        self._respiratory_events = None
