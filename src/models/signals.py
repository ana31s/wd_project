"""In-memory wearable signals on their original stored time axis."""

from copy import deepcopy
from math import isfinite
from typing import ClassVar

import numpy as np
from numpy.typing import ArrayLike

from src.config import STORAGE_SAMPLING_RATE


def validate_interval(start: float, end: float) -> None:
    """Require finite, ordered bounds. Equal bounds select an empty interval."""
    if not isfinite(start) or not isfinite(end) or start > end:
        raise ValueError("Expected finite interval bounds with start <= end")


def validate_timestamps(timestamps: np.ndarray) -> None:
    if (
        timestamps.ndim != 1
        or not np.isfinite(timestamps).all()
        or np.any(timestamps[1:] <= timestamps[:-1])
    ):
        raise ValueError("Timestamps must be one-dimensional, finite and strictly increasing")


class BaseSignal:
    """Stored rows of one signal, with missing values and repeated rows intact."""

    name: ClassVar[str] = ""
    columns: ClassVar[tuple[str, ...]] = ()
    original_sampling_rate: ClassVar[float | None] = None
    unit: ClassVar[str] = ""
    dimensions: ClassVar[int] = 1

    def __init__(
        self,
        timestamps: ArrayLike,
        values: ArrayLike,
        *,
        storage_sampling_rate: float | None = STORAGE_SAMPLING_RATE,
        signal_id: str | None = None,
        processing_history: tuple[str, ...] = (),
        metadata: dict[str, object] | None = None,
    ) -> None:
        self.timestamps = np.asarray(timestamps, dtype=np.float64)
        self.values = np.asarray(values)
        validate_timestamps(self.timestamps)
        expected_shape = (len(self.timestamps),)
        if self.dimensions > 1:
            expected_shape += (self.dimensions,)
        if self.values.shape != expected_shape or self.values.dtype.kind not in "iuf":
            raise ValueError(f"{self.name} requires numeric values of shape {expected_shape}")
        if storage_sampling_rate is not None and (
            not isfinite(storage_sampling_rate) or storage_sampling_rate <= 0
        ):
            raise ValueError("Storage sampling rate must be finite and positive")
        if storage_sampling_rate is None and self.original_sampling_rate is not None:
            raise ValueError(f"{self.name} requires a storage sampling rate")
        if signal_id is not None and (not isinstance(signal_id, str) or not signal_id.strip()):
            raise ValueError("signal_id must be a nonempty string")
        self.storage_sampling_rate = storage_sampling_rate
        self.signal_id = self.name if signal_id is None else signal_id
        self.processing_history = tuple(processing_history)
        self.metadata = dict(metadata) if metadata is not None else {}

    @property
    def n_samples(self) -> int:
        """Number of stored rows, including repeated and missing observations."""
        return len(self.timestamps)

    @property
    def duration(self) -> float:
        """Elapsed seconds between first and last stored timestamps."""
        return float(self.timestamps[-1] - self.timestamps[0]) if self.n_samples else 0.0

    def get_interval(self, start: float, end: float) -> "BaseSignal":
        validate_interval(start, end)
        left, right = np.searchsorted(self.timestamps, [start, end])
        result = deepcopy(self, {id(self.timestamps): self.timestamps[left:right].copy(),
                                 id(self.values): self.values[left:right].copy()})
        return result

    def copy(self) -> "BaseSignal":
        return deepcopy(self)


class BVPSignal(BaseSignal):
    name = "BVP"
    columns = ("BVP",)
    original_sampling_rate = 64.0
    unit = "arbitrary"


class EDASignal(BaseSignal):
    name = "EDA"
    columns = ("EDA",)
    original_sampling_rate = 4.0
    unit = "µS"


class TemperatureSignal(BaseSignal):
    name = "TEMP"
    columns = ("TEMP",)
    original_sampling_rate = 4.0
    unit = "°C"


class HRSignal(BaseSignal):
    name = "HR"
    columns = ("HR",)
    original_sampling_rate = 1.0
    unit = "bpm"


class ACCSignal(BaseSignal):
    name = "ACC"
    columns = ("ACC_X", "ACC_Y", "ACC_Z")
    original_sampling_rate = 32.0
    unit = "1/64 g"
    dimensions = 3


class IBISignal(BaseSignal):
    name = "IBI"
    columns = ("IBI",)
    unit = "ms"

    @property
    def representation(self) -> str:
        """A None storage rate describes externally validated beat intervals."""
        return "validated_beats" if self.storage_sampling_rate is None else "grid_aligned"
