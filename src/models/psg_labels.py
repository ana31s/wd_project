"""PSG stage coverage and source respiratory annotations."""

from dataclasses import dataclass
from math import floor, isclose, isfinite
from typing import Iterable

import numpy as np
from numpy.typing import ArrayLike

from src.config import PSGConfig, STAGES, STORAGE_SAMPLING_RATE
from src.models.signals import validate_interval, validate_timestamps

RESPIRATORY_COLUMNS = (
    "Obstructive_Apnea", "Central_Apnea", "Hypopnea", "Mixed_Apnea", "Multiple_Events",
)


@dataclass(frozen=True)
class StageInterval:
    start: float
    end: float
    stage: str

    def __post_init__(self) -> None:
        validate_interval(self.start, self.end)
        if self.start == self.end or self.stage not in STAGES:
            raise ValueError("Expected a positive-length interval with a supported PSG stage")


@dataclass(frozen=True)
class EventAnnotation:
    """One source event-flag column. Each value describes a stored row."""

    name: str
    timestamps: np.ndarray
    values: np.ndarray

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("Event annotation name must be a nonempty string")
        timestamps = np.asarray(self.timestamps)
        if timestamps.dtype.kind not in "iuf":
            raise ValueError("Event annotation timestamps must be numeric")
        timestamps = timestamps.astype(np.float64, copy=True)
        validate_timestamps(timestamps)
        values = np.asarray(self.values)
        if values.ndim != 1 or len(values) != len(timestamps):
            raise ValueError("Event annotation timestamps and values must have matching lengths")
        if values.dtype.kind not in "iuf":
            raise ValueError("Event annotation values must be numeric sample-level flags")
        if np.isinf(values).any() or not np.isin(values[~np.isnan(values)], [0, 1]).all():
            raise ValueError("Event annotation values must contain only 0, 1, or missing values")
        values = values.copy()
        timestamps.setflags(write=False)
        values.setflags(write=False)
        object.__setattr__(self, "timestamps", timestamps)
        object.__setattr__(self, "values", values)


class PSGLabels:
    """Query source stage samples or explicit half-open annotation intervals."""

    def __init__(
        self,
        timestamps: ArrayLike,
        stages: ArrayLike,
        *,
        storage_sampling_rate: float = STORAGE_SAMPLING_RATE,
        config: PSGConfig | None = None,
        epoch_intervals: Iterable[StageInterval] | None = None,
    ) -> None:
        self.timestamps = np.asarray(timestamps, dtype=np.float64).copy()
        self.stages = np.asarray(stages, dtype=str).copy()
        validate_timestamps(self.timestamps)
        if self.stages.shape != self.timestamps.shape or not np.isin(
            self.stages, [*STAGES, ""]
        ).all():
            raise ValueError("Expected one supported PSG stage per timestamp")
        if not isfinite(storage_sampling_rate) or storage_sampling_rate <= 0:
            raise ValueError("Storage sampling rate must be finite and positive")
        self.timestamps.setflags(write=False)
        self.stages.setflags(write=False)
        self.config = config if config is not None else PSGConfig()
        self.intervals = self._sample_intervals(storage_sampling_rate)
        self._starts = np.array([interval.start for interval in self.intervals])
        self._epoch_intervals = None
        self._epoch_starts = None
        if epoch_intervals is not None:
            self._set_epoch_intervals(epoch_intervals)

    @staticmethod
    def _validate_intervals(intervals: Iterable[StageInterval]) -> tuple[StageInterval, ...]:
        intervals = tuple(intervals)
        if any(a.end > b.start for a, b in zip(intervals, intervals[1:])):
            raise ValueError("PSG intervals must be ordered and non-overlapping")
        return intervals

    def _set_epoch_intervals(self, intervals: Iterable[StageInterval]) -> None:
        self._epoch_intervals = self._validate_intervals(intervals)
        self._epoch_starts = np.array([item.start for item in self._epoch_intervals])

    def _sample_intervals(self, rate: float) -> tuple[StageInterval, ...]:
        if not len(self.timestamps):
            return ()
        # Half a sample tolerates timestamp jitter while preserving missing grid rows.
        gaps = np.diff(self.timestamps) > 1.5 / rate
        stages = np.where(self.stages == "", "Missing", self.stages)
        splits = np.flatnonzero(gaps | (stages[1:] != stages[:-1])) + 1
        starts = np.r_[0, splits]
        stops = np.r_[splits, len(self.timestamps)]
        intervals = []
        for first, stop in zip(starts, stops):
            end = self.timestamps[stop - 1] + 1 / rate
            if stop < len(self.timestamps):
                end = self.timestamps[stop] if not gaps[stop - 1] else min(end, self.timestamps[stop])
            intervals.append(StageInterval(float(self.timestamps[first]), float(end), stages[first]))
        return tuple(intervals)

    @classmethod
    def from_intervals(
        cls, intervals: Iterable[StageInterval], *, config: PSGConfig | None = None
    ) -> "PSGLabels":
        """Accept explicit boundaries for recordings with variable epoch alignment."""
        intervals = cls._validate_intervals(intervals)
        result = cls([], [], config=config)
        result.intervals = intervals
        result._starts = np.array([interval.start for interval in intervals])
        return result

    @classmethod
    def from_epoch_intervals(
        cls, intervals: Iterable[StageInterval], *, config: PSGConfig | None = None
    ) -> "PSGLabels":
        """Create labels from supplied epoch bounds, including consecutive equal stages."""
        result = cls.from_intervals(intervals, config=config)
        result._set_epoch_intervals(result.intervals)
        return result

    def epoch_bounds(self, timestamp: float, config: PSGConfig | None = None) -> tuple[float, float]:
        """Find epoch bounds from explicit intervals or a configured constant origin."""
        config = self.config if config is None else config
        if not isfinite(timestamp):
            raise ValueError("Epoch lookup requires a finite timestamp")
        if self._epoch_intervals is not None:
            index = int(np.searchsorted(self._epoch_starts, timestamp, side="right")) - 1
            if index >= 0 and timestamp < self._epoch_intervals[index].end:
                item = self._epoch_intervals[index]
                return item.start, item.end
            raise ValueError("Timestamp is outside the explicitly supplied PSG epoch intervals")
        origin = config.epoch_origin_seconds
        if origin is None:
            raise ValueError("Epoch lookup requires explicit intervals or a known constant origin")
        duration = config.epoch_duration_seconds
        index = floor((timestamp - origin) / duration)
        return origin + index * duration, origin + (index + 1) * duration

    def get_epoch_index(self, timestamp: float, config: PSGConfig | None = None) -> int | None:
        """Return the epoch index containing a timestamp, or None outside explicit intervals."""
        config = self.config if config is None else config
        if not isfinite(timestamp):
            raise ValueError("Epoch lookup requires a finite timestamp")
        if self._epoch_intervals is None:
            origin = config.epoch_origin_seconds
            if origin is None:
                raise ValueError("Epoch lookup requires explicit intervals or a known constant origin")
            return floor((timestamp - origin) / config.epoch_duration_seconds)
        index = int(np.searchsorted(self._epoch_starts, timestamp, side="right")) - 1
        if index >= 0 and timestamp < self._epoch_intervals[index].end:
            return index
        return None

    def get_epoch_stage(self, timestamp: float, config: PSGConfig | None = None) -> str | None:
        """Return the configured stage for the epoch containing a timestamp."""
        config = self.config if config is None else config
        index = self.get_epoch_index(timestamp, config)
        if index is None:
            return None
        if self._epoch_intervals is not None:
            stage = self._epoch_intervals[index].stage
            if stage in config.excluded_stages:
                return None
            if stage == "Missing" and config.unknown_stage_policy != "allow":
                return None
            return stage
        return self.get_stage_for_window(*self.epoch_bounds(timestamp, config), config)

    def get_stage(self, timestamp: float) -> str | None:
        index = int(np.searchsorted(self._starts, timestamp, side="right")) - 1
        if index >= 0 and timestamp < self.intervals[index].end:
            return self.intervals[index].stage
        return None

    def get_stages(self, start: float, end: float) -> tuple[StageInterval, ...]:
        """Return annotation intervals clipped to the query, including Missing."""
        validate_interval(start, end)
        left = max(0, int(np.searchsorted(self._starts, start, side="right")) - 1)
        right = int(np.searchsorted(self._starts, end))
        return tuple(
            StageInterval(max(start, item.start), min(end, item.end), item.stage)
            for item in self.intervals[left:right]
            if max(start, item.start) < min(end, item.end)
        )

    def get_valid_intervals(self, config: PSGConfig | None = None) -> tuple[StageInterval, ...]:
        """Return included annotations, retaining explicit unknowns for inspection."""
        config = self.config if config is None else config
        return tuple(
            item for item in self.intervals
            if item.stage == "Missing" or item.stage not in config.excluded_stages
        )

    def get_stage_intervals(
        self, stage: str, config: PSGConfig | None = None
    ) -> tuple[StageInterval, ...]:
        config = self.config if config is None else config
        stages = config.stage_groups.get(stage, {stage})
        if not stages <= STAGES:
            raise ValueError(f"Unknown PSG stage or group: {stage}")
        return tuple(item for item in self.get_valid_intervals(config) if item.stage in stages)

    def get_stage_for_window(
        self, start: float, end: float, config: PSGConfig | None = None
    ) -> str | None:
        """Return a stage, Missing, Mixed, or None for a rejected query."""
        config = self.config if config is None else config
        covered_until = start
        durations: dict[str, float] = {}
        for item in self.get_stages(start, end):
            if not isclose(item.start, covered_until, rel_tol=0.0, abs_tol=1e-9):
                return None
            if item.stage == "Missing":
                if config.unknown_stage_policy != "allow":
                    return None
            elif item.stage in config.excluded_stages:
                return None
            covered_until = item.end
            durations[item.stage] = durations.get(item.stage, 0.0) + (item.end - item.start)
        if not isclose(covered_until, end, rel_tol=0.0, abs_tol=1e-9) or not durations:
            return None
        if "Missing" in durations:
            return "Missing" if config.unknown_stage_policy == "allow" else None
        if len(durations) == 1:
            return next(iter(durations))
        if config.transition_policy == "allow_mixed":
            return "Mixed"
        if config.transition_policy == "majority_stage":
            winner = max(durations, key=durations.__getitem__)
            if durations[winner] > (end - start) / 2:
                return winner
        return None
