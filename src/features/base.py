"""Shared feature-extractor interfaces and non-mutating signal observations."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from math import isfinite
from numbers import Integral, Real
from typing import ClassVar

import numpy as np

from src.config import FeatureConfig
from src.models.signals import BaseSignal
from src.features.results import FeatureResult, FeatureStatus


@dataclass(frozen=True)
class FeatureInput:
    """Array views and sampling metadata passed to a feature extractor."""

    name: str
    timestamps: np.ndarray
    values: np.ndarray
    storage_sampling_rate: float | None
    original_sampling_rate: float | None
    unit: str
    representation: str | None = None
    segment_ranges: tuple[tuple[int, int], ...] = ()
    metadata: dict[str, object] = field(default_factory=dict)
    observations_are_independent: bool = False
    represented_grid_rows: int | None = None
    represented_valid_grid_rows: int | None = None

    @classmethod
    def from_signal(cls, signal: BaseSignal) -> "FeatureInput":
        segment_ranges = _contiguous_ranges(signal)
        return cls(
            name=signal.name,
            timestamps=signal.timestamps,
            values=signal.values,
            storage_sampling_rate=signal.storage_sampling_rate,
            original_sampling_rate=signal.original_sampling_rate,
            unit=signal.unit,
            representation=getattr(signal, "representation", None),
            segment_ranges=segment_ranges,
            metadata=dict(signal.metadata),
        )

    def __post_init__(self) -> None:
        timestamps = np.asarray(self.timestamps)
        values = np.asarray(self.values)
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("Feature input requires a nonempty signal name")
        if (
            timestamps.ndim != 1
            or timestamps.dtype.kind not in "iuf"
            or not np.isfinite(timestamps).all()
            or np.any(timestamps[1:] <= timestamps[:-1])
        ):
            raise ValueError("Feature input timestamps must be finite and strictly increasing")
        if (
            values.ndim not in {1, 2}
            or values.shape[0] != len(timestamps)
            or values.dtype.kind not in "iuf"
        ):
            raise ValueError("Feature input values must be numeric and aligned to timestamps")
        for field_name in ("storage_sampling_rate", "original_sampling_rate"):
            rate = getattr(self, field_name)
            if rate is not None and (
                isinstance(rate, bool) or not isinstance(rate, Real)
                or not isfinite(rate) or rate <= 0
            ):
                raise ValueError(f"{field_name} must be finite and positive when provided")
        ranges = self.segment_ranges or ((0, len(timestamps)),)
        previous_stop = 0
        for start, stop in ranges:
            if (
                isinstance(start, bool) or isinstance(stop, bool)
                or not isinstance(start, Integral) or not isinstance(stop, Integral)
                or start < previous_stop or start < 0 or stop < start
                or stop > len(timestamps)
            ):
                raise ValueError("Feature input segment ranges must be ordered and in bounds")
            previous_stop = int(stop)
        object.__setattr__(
            self, "segment_ranges",
            tuple((int(start), int(stop)) for start, stop in ranges),
        )
        if self.represented_grid_rows is not None and (
            isinstance(self.represented_grid_rows, bool)
            or not isinstance(self.represented_grid_rows, Integral)
            or self.represented_grid_rows < len(timestamps)
            or self.represented_grid_rows < 0
        ):
            raise ValueError("represented_grid_rows cannot be less than the supplied rows")
        if self.represented_valid_grid_rows is not None and (
            isinstance(self.represented_valid_grid_rows, bool)
            or not isinstance(self.represented_valid_grid_rows, Integral)
            or self.represented_valid_grid_rows < 0
            or self.represented_valid_grid_rows > (
                self.represented_grid_rows
                if self.represented_grid_rows is not None else len(timestamps)
            )
        ):
            raise ValueError("represented_valid_grid_rows is out of bounds")
        if self.represented_grid_rows is not None:
            object.__setattr__(self, "represented_grid_rows", int(self.represented_grid_rows))
        if self.represented_valid_grid_rows is not None:
            object.__setattr__(
                self, "represented_valid_grid_rows", int(self.represented_valid_grid_rows)
            )

    @property
    def stored_rows(self) -> int:
        return (
            len(self.timestamps) if self.represented_grid_rows is None
            else self.represented_grid_rows
        )

    def valid_grid_rows(self, validity_mask: np.ndarray | None) -> int:
        if self.represented_valid_grid_rows is not None:
            return self.represented_valid_grid_rows
        mask = _validated_mask(validity_mask, self)
        finite = np.isfinite(self.values)
        if finite.ndim > 1:
            finite = np.all(finite, axis=tuple(range(1, finite.ndim)))
        return int(np.count_nonzero(mask & finite))

    def candidate_indices(self, config: FeatureConfig) -> np.ndarray:
        return _candidate_indices(self, config)


def _contiguous_ranges(signal: BaseSignal) -> tuple[tuple[int, int], ...]:
    count = signal.n_samples
    if not count:
        return ()
    breaks = set()
    declared = signal.metadata.get("segment_start_indices", ())
    for value in declared:
        index = int(value)
        if 0 < index < count:
            breaks.add(index)
    rate = signal.storage_sampling_rate or signal.original_sampling_rate
    if rate is not None and count > 1:
        gaps = np.flatnonzero(np.diff(signal.timestamps) > 1.5 / rate) + 1
        breaks.update(int(index) for index in gaps)
    starts = [0, *sorted(breaks)]
    stops = [*starts[1:], count]
    return tuple(zip(starts, stops))


def _candidate_indices(data: FeatureInput, config: FeatureConfig) -> np.ndarray:
    if (
        data.observations_are_independent
        or config.resampling_policy == "stored_grid"
        or data.original_sampling_rate is None
        or data.storage_sampling_rate is None
        or data.original_sampling_rate >= data.storage_sampling_rate
    ):
        return np.arange(len(data.timestamps), dtype=int)

    period = 1.0 / data.original_sampling_rate
    tolerance = 0.5 / data.storage_sampling_rate
    minimum_spacing = max(period * 0.5, period - tolerance)
    selected: list[int] = []
    for start, stop in data.segment_ranges:
        if start == stop:
            continue
        representatives = [start]
        for index in range(start + 1, stop):
            if (
                data.timestamps[index] - data.timestamps[representatives[-1]]
                >= minimum_spacing
            ):
                representatives.append(index)
        selected.extend(representatives)
    return np.asarray(selected, dtype=int)


def _uses_all_rows(data: FeatureInput, config: FeatureConfig) -> bool:
    return (
        data.observations_are_independent
        or config.resampling_policy == "stored_grid"
        or data.original_sampling_rate is None
        or data.storage_sampling_rate is None
        or data.original_sampling_rate >= data.storage_sampling_rate
    )


def _validated_mask(mask: np.ndarray | None, data: FeatureInput) -> np.ndarray:
    if mask is None:
        return np.ones(len(data.timestamps), dtype=bool)
    result = np.asarray(mask)
    if result.dtype.kind != "b" or result.shape != (len(data.timestamps),):
        raise ValueError("validity_mask must be boolean with one entry per stored row")
    return result


def _observation_rows(
    data: FeatureInput, validity_mask: np.ndarray | None, config: FeatureConfig
) -> tuple[np.ndarray, np.ndarray, int]:
    all_rows = _uses_all_rows(data, config)
    if all_rows:
        values = data.values
        valid_mask = _validated_mask(validity_mask, data)
        candidates = len(data.timestamps)
    else:
        indices = _candidate_indices(data, config)
        values = data.values[indices]
        valid_mask = _validated_mask(validity_mask, data)[indices]
        candidates = len(indices)
    finite = np.isfinite(values)
    if finite.ndim > 1:
        finite = np.all(finite, axis=tuple(range(1, finite.ndim)))
    valid = valid_mask & finite
    return values, valid, candidates


def _status(
    valid_count: int, candidates: int, config: FeatureConfig
) -> tuple[FeatureStatus, str | None]:
    coverage = valid_count / candidates if candidates else 0.0
    if valid_count < config.minimum_valid_observations:
        return FeatureStatus.INSUFFICIENT_DATA, "insufficient_valid_observations"
    if (
        config.minimum_valid_coverage is not None
        and coverage < config.minimum_valid_coverage
    ):
        return FeatureStatus.INSUFFICIENT_DATA, "insufficient_valid_coverage"
    return FeatureStatus.EXTRACTED, None


class BaseFeatureExtractor(ABC):
    """Common contract for independently testable, non-mutating extractors."""

    name: ClassVar[str]
    supported_signals: ClassVar[frozenset[str]]

    def __init__(self, config: FeatureConfig | None = None) -> None:
        self.config = config if config is not None else FeatureConfig()

    def supports(self, signal_name: str) -> bool:
        return signal_name in self.supported_signals

    def _input(self, signal: BaseSignal | FeatureInput) -> FeatureInput:
        return signal if isinstance(signal, FeatureInput) else FeatureInput.from_signal(signal)

    @abstractmethod
    def extract(
        self,
        signal: BaseSignal | FeatureInput,
        validity_mask: np.ndarray | None = None,
    ) -> FeatureResult:
        """Calculate configured numeric features without changing source samples."""
