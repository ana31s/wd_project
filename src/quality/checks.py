"""Initial signal QC checks for missingness, timing, flatlines, changes, and ranges."""

from collections.abc import Mapping
from math import ceil, isfinite
from numbers import Real

import numpy as np

from src.models.signals import BaseSignal
from src.quality.base import QualityCheck
from src.quality.results import QCInterval, QualityCheckResult, QCStatus

_ACC_AXES = {"ACC_X": 0, "ACC_Y": 1, "ACC_Z": 2}


def _resolve(
    defaults: Mapping[str, object], overrides: Mapping[str, object] | None
) -> dict[str, object]:
    overrides = {} if overrides is None else overrides
    unknown = set(overrides).difference(defaults)
    if unknown:
        raise ValueError(f"Unknown QC parameter(s): {sorted(unknown)}")
    return {**defaults, **overrides}


def _number(value: object, name: str, *, minimum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    number = float(value)
    if minimum is not None and number < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return number


def _axis_values(signal: BaseSignal, axis: object) -> np.ndarray:
    values = np.asarray(signal.values)
    if values.ndim == 1:
        if axis not in (None, signal.name):
            raise ValueError(f"{signal.name} does not have axis {axis!r}")
        return values
    if values.ndim != 2 or values.shape[1] != 3:
        raise ValueError("QC supports only one-dimensional signals or three-axis ACC")
    if axis is None:
        return values
    if axis not in _ACC_AXES:
        raise ValueError(f"Unknown ACC axis: {axis!r}")
    return values[:, _ACC_AXES[axis]]


def _segment_starts(signal: BaseSignal, configured: object) -> set[int]:
    indices = configured
    if indices is None:
        indices = getattr(signal, "metadata", {}).get("segment_start_indices", ())
    try:
        values = tuple(indices)
    except TypeError as exc:
        raise ValueError("segment_start_indices must be an iterable of sample indices") from exc
    count = len(signal.timestamps)
    if any(
        isinstance(index, bool)
        or not isinstance(index, (int, np.integer))
        or not 0 < int(index) < count
        for index in values
    ):
        raise ValueError("segment_start_indices must contain indices from 1 to n_samples - 1")
    return {int(index) for index in values}


def _segments(
    signal: BaseSignal,
    segment_starts: set[int],
    tolerance_seconds: float = 0.0,
) -> tuple[tuple[int, int], ...]:
    timestamps = np.asarray(signal.timestamps, dtype=np.float64)
    count = len(timestamps)
    if count == 0:
        return ()
    rate = getattr(signal, "storage_sampling_rate", None)
    if rate is None:
        rate = getattr(signal, "original_sampling_rate", None)
    rate = None if rate is None else _number(rate, "sampling_rate", minimum=0.0)
    if rate == 0:
        raise ValueError("sampling_rate must be positive")
    max_step = None if rate is None else 1.5 / rate + tolerance_seconds
    breaks = set(segment_starts)
    for index, delta in enumerate(np.diff(timestamps), start=1):
        if delta <= 0 or (max_step is not None and delta > max_step):
            breaks.add(index)
    boundaries = [0, *sorted(index for index in breaks if 0 < index < count), count]
    return tuple(zip(boundaries[:-1], boundaries[1:]))


def _result(
    signal: BaseSignal,
    check: QualityCheck,
    *,
    evaluated_samples: int,
    flagged_mask: np.ndarray,
    validity_mask: np.ndarray,
    intervals: tuple[QCInterval, ...] = (),
    metrics: Mapping[str, object] | None = None,
    parameters: Mapping[str, object] | None = None,
) -> QualityCheckResult:
    failed = bool(np.any(flagged_mask)) or bool(intervals)
    return QualityCheckResult(
        signal_name=signal.name,
        check_name=check.name,
        category=check.category,
        status=QCStatus.FAILED if failed else QCStatus.PASSED,
        sample_count=len(signal.timestamps),
        evaluated_samples=evaluated_samples,
        flagged_mask=flagged_mask,
        validity_mask=validity_mask,
        flagged_intervals=intervals,
        metrics={} if metrics is None else metrics,
        parameters={} if parameters is None else parameters,
    )


class MissingValueCheck(QualityCheck):
    name = "missing_values"
    category = "invalid"

    def run(
        self, signal: BaseSignal, config: Mapping[str, object] | None = None
    ) -> QualityCheckResult:
        parameters = _resolve({}, config)
        count = len(signal.timestamps)
        if count == 0:
            return self.skipped(signal, "Signal is empty", parameters)
        values = np.asarray(signal.values)
        finite = np.isfinite(values)
        valid = finite if finite.ndim == 1 else np.all(finite, axis=tuple(range(1, finite.ndim)))
        flagged = ~valid
        return _result(
            signal, self, evaluated_samples=count, flagged_mask=flagged,
            validity_mask=valid, metrics={"invalid_samples": int(np.count_nonzero(flagged))},
            parameters=parameters,
        )


class TimestampIntegrityCheck(QualityCheck):
    name = "timestamp_integrity"
    category = "structural"

    def __init__(
        self, *, tolerance_seconds: float = 1e-4, expected_sampling_rate: float | None = None
    ) -> None:
        self.tolerance_seconds = _number(
            tolerance_seconds, "tolerance_seconds", minimum=0.0
        )
        self.expected_sampling_rate = (
            None if expected_sampling_rate is None else _number(
                expected_sampling_rate, "expected_sampling_rate", minimum=0.0
            )
        )
        if self.expected_sampling_rate == 0:
            raise ValueError("expected_sampling_rate must be positive")

    def run(
        self, signal: BaseSignal, config: Mapping[str, object] | None = None
    ) -> QualityCheckResult:
        parameters = _resolve({
            "tolerance_seconds": self.tolerance_seconds,
            "expected_sampling_rate": self.expected_sampling_rate,
            "segment_start_indices": None,
        }, config)
        tolerance = _number(parameters["tolerance_seconds"], "tolerance_seconds", minimum=0)
        rate_value = parameters["expected_sampling_rate"]
        if rate_value is None:
            rate_value = getattr(signal, "storage_sampling_rate", None)
        if rate_value is None:
            rate_value = getattr(signal, "original_sampling_rate", None)
        rate = None if rate_value is None else _number(
            rate_value, "expected_sampling_rate", minimum=0
        )
        if rate == 0:
            raise ValueError("expected_sampling_rate must be positive")
        count = len(signal.timestamps)
        resolved = {**parameters, "expected_sampling_rate": rate}
        if count == 0:
            return self.skipped(signal, "Signal is empty", resolved)

        timestamps = np.asarray(signal.timestamps, dtype=np.float64)
        flagged = ~np.isfinite(timestamps)
        intervals = []
        segment_starts = _segment_starts(signal, parameters["segment_start_indices"])
        resolved["segment_start_indices"] = tuple(sorted(segment_starts))
        gap_durations = []
        period = None if rate is None else 1.0 / rate
        deltas = np.diff(timestamps)
        finite_pairs = np.isfinite(timestamps[:-1]) & np.isfinite(timestamps[1:])
        anomalous = ~finite_pairs | (deltas <= 0)
        if period is not None:
            gaps = deltas > period + tolerance
            if segment_starts:
                gaps[np.array(sorted(segment_starts)) - 1] = False
            anomalous |= gaps
        for index in np.flatnonzero(anomalous) + 1:
            delta = deltas[index - 1]
            previous, current = timestamps[index - 1], timestamps[index]
            if not np.isfinite(previous) or not np.isfinite(current):
                flagged[index] = True
                intervals.append(QCInterval(
                    float(previous) if np.isfinite(previous) else None,
                    float(current) if np.isfinite(current) else None,
                    "non_finite_timestamp", index - 1, index + 1,
                ))
            elif delta == 0:
                flagged[index] = True
                intervals.append(QCInterval(
                    float(previous), float(current), "duplicate_timestamp", index - 1, index + 1
                ))
            elif delta < 0:
                flagged[index] = True
                intervals.append(QCInterval(
                    float(min(previous, current)), float(max(previous, current)),
                    "non_monotonic_timestamp",
                    index - 1, index + 1,
                ))
            elif period is not None and index not in segment_starts and delta > period + tolerance:
                gap = float(delta - period)
                gap_durations.append(gap)
                intervals.append(QCInterval(
                    float(previous + period), float(current), "unexpected_sampling_gap",
                    index - 1, index + 1,
                ))
        result = _result(
            signal, self, evaluated_samples=count, flagged_mask=flagged,
            validity_mask=~flagged, intervals=tuple(intervals),
            metrics={
                "gap_count": len(gap_durations),
                "gap_durations_seconds": tuple(gap_durations),
                "expected_sampling_rate": rate,
            },
            parameters=resolved,
        )
        return result


class FlatlineCheck(QualityCheck):
    name = "flatline"
    category = "suspicious"

    def __init__(
        self,
        *,
        window_seconds: float = 10.0,
        min_variation: float = 0.0,
        min_samples: int = 3,
        axis: str | None = None,
        timestamp_tolerance_seconds: float = 1e-4,
        allow_grid_aligned_ibi: bool = False,
    ) -> None:
        self.window_seconds = _number(window_seconds, "window_seconds", minimum=0.0)
        if self.window_seconds == 0:
            raise ValueError("window_seconds must be positive")
        self.min_variation = _number(min_variation, "min_variation", minimum=0.0)
        if isinstance(min_samples, bool) or not isinstance(min_samples, int) or min_samples < 2:
            raise ValueError("min_samples must be an integer of at least 2")
        self.min_samples = min_samples
        self.axis = axis
        self.timestamp_tolerance_seconds = _number(
            timestamp_tolerance_seconds, "timestamp_tolerance_seconds", minimum=0.0
        )
        if not isinstance(allow_grid_aligned_ibi, bool):
            raise ValueError("allow_grid_aligned_ibi must be a boolean")
        self.allow_grid_aligned_ibi = bool(allow_grid_aligned_ibi)

    def run(
        self, signal: BaseSignal, config: Mapping[str, object] | None = None
    ) -> QualityCheckResult:
        parameters = _resolve({
            "window_seconds": self.window_seconds,
            "min_variation": self.min_variation,
            "min_samples": self.min_samples,
            "axis": self.axis,
            "timestamp_tolerance_seconds": self.timestamp_tolerance_seconds,
            "allow_grid_aligned_ibi": self.allow_grid_aligned_ibi,
            "segment_start_indices": None,
        }, config)
        window = _number(parameters["window_seconds"], "window_seconds", minimum=0.0)
        variation_limit = _number(parameters["min_variation"], "min_variation", minimum=0.0)
        min_samples = parameters["min_samples"]
        if isinstance(min_samples, bool) or not isinstance(min_samples, int) or min_samples < 2:
            raise ValueError("min_samples must be an integer of at least 2")
        if not isinstance(parameters["allow_grid_aligned_ibi"], bool):
            raise ValueError("allow_grid_aligned_ibi must be a boolean")
        if window == 0:
            raise ValueError("window_seconds must be positive")
        count = len(signal.timestamps)
        if count == 0:
            return self.skipped(signal, "Signal is empty", parameters)
        if (
            signal.name == "IBI"
            and getattr(signal, "representation", None) == "grid_aligned"
            and not parameters["allow_grid_aligned_ibi"]
        ):
            return self.skipped(
                signal, "Grid-aligned IBI is not treated as a flatline by default", parameters
            )

        original_rate = getattr(signal, "original_sampling_rate", None)
        if original_rate is None:
            original_rate = getattr(signal, "storage_sampling_rate", None)
        if original_rate is None or _number(original_rate, "original_sampling_rate", minimum=0) == 0:
            return self.skipped(signal, "No expected observation rate is available", parameters)
        original_period = 1.0 / float(original_rate)
        storage_rate = getattr(signal, "storage_sampling_rate", None)
        spacing_tolerance = (
            0.5 / float(storage_rate) if storage_rate is not None
            else original_period * 0.05
        )
        minimum_spacing = max(original_period * 0.5, original_period - spacing_tolerance)
        values = _axis_values(signal, parameters["axis"])
        if values.ndim == 1:
            finite_rows = np.isfinite(values)
        else:
            finite_rows = np.all(np.isfinite(values), axis=1)
        timestamps = np.asarray(signal.timestamps, dtype=np.float64)
        tolerance = _number(
            parameters["timestamp_tolerance_seconds"],
            "timestamp_tolerance_seconds", minimum=0.0,
        )
        starts = _segment_starts(signal, parameters["segment_start_indices"])
        parameters = {**parameters, "segment_start_indices": tuple(sorted(starts))}
        segments = _segments(signal, starts, tolerance)
        flagged = np.zeros(count, dtype=bool)
        evaluated_mask = np.zeros(count, dtype=bool)
        intervals = []
        flagged_axes = set()
        evaluated_windows = 0
        effective_observations = 0

        for first, stop in segments:
            if first == stop:
                continue
            segment_start = timestamps[first]
            segment_end = timestamps[stop - 1] + (
                1.0 / float(getattr(signal, "storage_sampling_rate", None) or original_rate)
            )
            window_count = max(1, ceil((segment_end - segment_start) / window))
            for window_index in range(window_count):
                start = segment_start + window_index * window
                end = min(start + window, segment_end)
                left = max(first, int(np.searchsorted(timestamps, start, side="left")))
                right = min(stop, int(np.searchsorted(timestamps, end, side="left")))
                rows = np.arange(left, right)
                if len(rows) == 0 or not finite_rows[rows].all():
                    continue
                representatives = [int(rows[0])]
                for row in rows[1:]:
                    if timestamps[row] - timestamps[representatives[-1]] >= minimum_spacing:
                        representatives.append(int(row))
                if len(representatives) < min_samples:
                    continue
                evaluated_windows += 1
                effective_observations += len(representatives)
                evaluated_mask[rows] = True
                selected = values[representatives]
                variations = (
                    np.ptp(selected, axis=0) if selected.ndim == 2
                    else np.array([np.ptp(selected)])
                )
                flat_axes = np.flatnonzero(variations <= variation_limit)
                if len(flat_axes):
                    flagged[rows] = True
                    if selected.ndim == 2:
                        axis_names = tuple(_ACC_AXES)
                        flagged_axes.update(axis_names[index] for index in flat_axes)
                    elif parameters["axis"] is not None:
                        flagged_axes.add(parameters["axis"])
                    intervals.append(QCInterval(
                        float(timestamps[rows[0]]), float(end),
                        "low_variation_window", int(rows[0]), int(rows[-1]) + 1,
                    ))

        if evaluated_windows == 0:
            return self.skipped(
                signal, "No finite windows contained enough independent observations", parameters
            )
        return _result(
            signal, self, evaluated_samples=int(np.count_nonzero(evaluated_mask)),
            flagged_mask=flagged, validity_mask=evaluated_mask & ~flagged,
            intervals=tuple(intervals),
            metrics={
                "evaluated_windows": evaluated_windows,
                "effective_observations": effective_observations,
                "axis": parameters["axis"],
                "flatline_axes": tuple(sorted(flagged_axes)),
            },
            parameters=parameters,
        )


class AbruptChangeCheck(QualityCheck):
    name = "abrupt_change"
    category = "suspicious"

    def __init__(
        self,
        *,
        absolute_threshold: float | None = None,
        robust_multiplier: float | None = None,
        axis: str | None = None,
        timestamp_tolerance_seconds: float = 1e-4,
    ) -> None:
        self.absolute_threshold = (
            None if absolute_threshold is None
            else _number(absolute_threshold, "absolute_threshold", minimum=0.0)
        )
        self.robust_multiplier = (
            None if robust_multiplier is None
            else _number(robust_multiplier, "robust_multiplier", minimum=0.0)
        )
        self.axis = axis
        self.timestamp_tolerance_seconds = _number(
            timestamp_tolerance_seconds, "timestamp_tolerance_seconds", minimum=0.0
        )

    def run(
        self, signal: BaseSignal, config: Mapping[str, object] | None = None
    ) -> QualityCheckResult:
        parameters = _resolve({
            "absolute_threshold": self.absolute_threshold,
            "robust_multiplier": self.robust_multiplier,
            "axis": self.axis,
            "timestamp_tolerance_seconds": self.timestamp_tolerance_seconds,
            "segment_start_indices": None,
        }, config)
        absolute = parameters["absolute_threshold"]
        robust_multiplier = parameters["robust_multiplier"]
        if absolute is not None:
            absolute = _number(absolute, "absolute_threshold", minimum=0.0)
        if robust_multiplier is not None:
            robust_multiplier = _number(robust_multiplier, "robust_multiplier", minimum=0.0)
        resolved = {**parameters, "absolute_threshold": absolute,
                    "robust_multiplier": robust_multiplier}
        count = len(signal.timestamps)
        if count == 0:
            return self.skipped(signal, "Signal is empty", resolved)
        if absolute is None and robust_multiplier is None:
            return self.skipped(signal, "No absolute or robust threshold is configured", resolved)

        values = _axis_values(signal, parameters["axis"])
        timestamps = np.asarray(signal.timestamps, dtype=np.float64)
        storage_rate = getattr(signal, "storage_sampling_rate", None)
        if storage_rate is not None:
            storage_rate = _number(storage_rate, "storage_sampling_rate", minimum=0.0)
            if storage_rate == 0:
                raise ValueError("storage_sampling_rate must be positive")
        tolerance = _number(
            parameters["timestamp_tolerance_seconds"],
            "timestamp_tolerance_seconds", minimum=0.0,
        )
        starts = _segment_starts(signal, parameters["segment_start_indices"])
        resolved["segment_start_indices"] = tuple(sorted(starts))
        valid_pairs = np.isfinite(values[:-1]) & np.isfinite(values[1:])
        if values.ndim == 2:
            valid_pairs = np.all(valid_pairs, axis=1)
            deltas = np.max(np.abs(np.diff(values, axis=0)), axis=1)
        else:
            deltas = np.abs(np.diff(values))
        time_deltas = np.diff(timestamps)
        valid_pairs &= time_deltas > 0
        if storage_rate is not None:
            valid_pairs &= time_deltas <= 1.5 / float(storage_rate) + tolerance
        if starts:
            valid_pairs[np.array(sorted(starts)) - 1] = False
        observed = deltas[valid_pairs]
        if len(observed) == 0:
            return self.skipped(signal, "No adjacent finite samples in contiguous segments", resolved)

        robust_threshold = None
        if robust_multiplier is not None:
            median = float(np.median(observed))
            mad = float(np.median(np.abs(observed - median)))
            robust_threshold = median + robust_multiplier * 1.4826 * mad
        thresholds = [value for value in (absolute, robust_threshold) if value is not None]
        threshold = max(thresholds)
        candidate_pairs = valid_pairs & (deltas > threshold)
        flagged = np.zeros(count, dtype=bool)
        intervals = []
        for pair_index in np.flatnonzero(candidate_pairs):
            sample_index = int(pair_index + 1)
            flagged[sample_index] = True
            intervals.append(QCInterval(
                float(timestamps[pair_index]), float(timestamps[sample_index]),
                "abrupt_change_candidate", int(pair_index), sample_index + 1,
            ))
        evaluated_mask = np.zeros(count, dtype=bool)
        evaluated_indices = np.flatnonzero(valid_pairs)
        evaluated_mask[evaluated_indices] = True
        evaluated_mask[evaluated_indices + 1] = True
        return _result(
            signal, self, evaluated_samples=int(np.count_nonzero(evaluated_mask)),
            flagged_mask=flagged, validity_mask=evaluated_mask & ~flagged,
            intervals=tuple(intervals),
            metrics={
                "valid_adjacent_pairs": int(np.count_nonzero(valid_pairs)),
                "maximum_change": float(np.max(observed)),
                "robust_threshold": robust_threshold,
                "threshold_used": threshold,
                "axis": parameters["axis"],
            },
            parameters=resolved,
        )


class RangeCheck(QualityCheck):
    name = "range"
    category = "invalid"

    def __init__(
        self,
        *,
        lower: float | None = None,
        upper: float | None = None,
        axis: str | None = None,
    ) -> None:
        self.lower = None if lower is None else _number(lower, "lower")
        self.upper = None if upper is None else _number(upper, "upper")
        self.axis = axis
        if self.lower is not None and self.upper is not None and self.lower >= self.upper:
            raise ValueError("lower must be less than upper")

    def run(
        self, signal: BaseSignal, config: Mapping[str, object] | None = None
    ) -> QualityCheckResult:
        parameters = _resolve({
            "lower": self.lower, "upper": self.upper, "axis": self.axis,
        }, config)
        lower = None if parameters["lower"] is None else _number(parameters["lower"], "lower")
        upper = None if parameters["upper"] is None else _number(parameters["upper"], "upper")
        resolved = {**parameters, "lower": lower, "upper": upper}
        if lower is not None and upper is not None and lower >= upper:
            raise ValueError("lower must be less than upper")
        if lower is None and upper is None:
            return self.skipped(signal, "No range bounds are configured", resolved)
        count = len(signal.timestamps)
        if count == 0:
            return self.skipped(signal, "Signal is empty", resolved)
        values = _axis_values(signal, parameters["axis"])
        finite = np.isfinite(values)
        if values.ndim == 1:
            finite_rows = finite
            outside = np.zeros(count, dtype=bool)
            if lower is not None:
                outside |= finite & (values < lower)
            if upper is not None:
                outside |= finite & (values > upper)
            observed = values[finite]
        else:
            finite_rows = np.all(finite, axis=1)
            outside_values = np.zeros_like(values, dtype=bool)
            if lower is not None:
                outside_values |= finite & (values < lower)
            if upper is not None:
                outside_values |= finite & (values > upper)
            outside_values &= finite_rows[:, np.newaxis]
            outside = np.any(outside_values, axis=1)
            observed = values[finite_rows]
        if len(observed) == 0:
            return self.skipped(signal, "No finite samples are available for range evaluation", resolved)
        return _result(
            signal, self, evaluated_samples=int(np.count_nonzero(finite_rows)),
            flagged_mask=outside, validity_mask=finite_rows & ~outside,
            metrics={
                "observed_minimum": float(np.min(observed)),
                "observed_maximum": float(np.max(observed)),
                "out_of_range_samples": int(np.count_nonzero(outside)),
                "axis": parameters["axis"],
            },
            parameters=resolved,
        )
