"""Time-based analysis windows aligned to signal timestamps and PSG annotations."""

from dataclasses import dataclass, field, replace
from math import ceil, isclose
from typing import Mapping

import numpy as np
import pandas as pd

from src.config import STAGES, WindowConfig
from src.models.psg_labels import PSGLabels
from src.models.signals import BaseSignal
from src.processing.preprocessing import ProcessedSignal

SignalInput = BaseSignal | ProcessedSignal


@dataclass(frozen=True)
class WindowDataSegment:
    """A contiguous, zero-copy view into one source signal."""

    source: BaseSignal
    validity: np.ndarray
    start_index: int
    stop_index: int

    @property
    def timestamps(self) -> np.ndarray:
        view = self.source.timestamps[self.start_index:self.stop_index].view()
        view.setflags(write=False)
        return view

    @property
    def values(self) -> np.ndarray:
        view = self.source.values[self.start_index:self.stop_index].view()
        view.setflags(write=False)
        return view

    @property
    def validity_mask(self) -> np.ndarray:
        view = self.validity[self.start_index:self.stop_index].view()
        view.setflags(write=False)
        return view


@dataclass(frozen=True)
class SignalWindow:
    """Per-signal data and coverage for a shared time window."""

    signal_name: str
    signal_id: str | None
    segments: tuple[WindowDataSegment, ...]
    observed_sample_count: int
    valid_sample_count: int
    expected_grid_sample_count: int
    valid_sample_percentage: float
    grid_row_coverage_percentage: float
    independent_observation_count: int | None
    valid_independent_observation_count: int | None
    independent_observation_percentage: float | None
    status: str
    accepted: bool
    incomplete: bool
    incomplete_reason: str | None = None
    rejection_reason: str | None = None
    processing_history: tuple[str, ...] = ()
    quality_metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "processing_history", tuple(self.processing_history))
        object.__setattr__(self, "quality_metadata", dict(self.quality_metadata))


@dataclass(frozen=True)
class AnalysisWindow:
    """One shared time window with stage metadata and independent signal results."""

    start: float
    end: float
    patient_id: str | None
    recording_id: str | None
    stage: str | None
    stage_coverage: Mapping[str, float] = field(default_factory=dict)
    unannotated_stage_coverage: float | None = None
    stage_status: str = "not_evaluated"
    stage_rejection_reason: str | None = None
    signals: Mapping[str, SignalWindow] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "stage_coverage", dict(self.stage_coverage))
        object.__setattr__(self, "signals", dict(self.signals))

    @property
    def duration_seconds(self) -> float:
        return self.end - self.start

    @property
    def accepted(self) -> bool:
        return self.stage_status != "rejected" and any(
            result.accepted for result in self.signals.values()
        )

    @property
    def status(self) -> str:
        if self.stage_status == "rejected":
            return "rejected"
        accepted = [result for result in self.signals.values() if result.accepted]
        if any(result.status == "accepted" for result in accepted):
            return "accepted"
        if accepted:
            return "incomplete"
        return "rejected"

    @property
    def rejection_reason(self) -> str | None:
        if self.stage_status == "rejected":
            return self.stage_rejection_reason
        if self.accepted:
            return None
        reasons = [
            result.rejection_reason for result in self.signals.values()
            if result.rejection_reason is not None
        ]
        return "; ".join(dict.fromkeys(reasons)) or "no_usable_signal"


class WindowGenerator:
    def __init__(self, config: WindowConfig) -> None:
        self.config = config

    def generate(
        self,
        signal: SignalInput,
        *,
        psg_labels: PSGLabels | None = None,
        patient_id: str | None = None,
        recording_id: str | None = None,
        validity_mask: np.ndarray | None = None,
    ) -> tuple[AnalysisWindow, ...]:
        name = signal.source.name if isinstance(signal, ProcessedSignal) else signal.name
        masks = None if validity_mask is None else {name: validity_mask}
        return self.generate_many(
            {name: signal},
            psg_labels=psg_labels,
            patient_id=patient_id,
            recording_id=recording_id,
            validity_masks=masks,
        )

    def generate_many(
        self,
        signals: Mapping[str, SignalInput],
        *,
        psg_labels: PSGLabels | None = None,
        patient_id: str | None = None,
        recording_id: str | None = None,
        validity_masks: Mapping[str, np.ndarray] | None = None,
    ) -> tuple[AnalysisWindow, ...]:
        """Use shared time bounds while retaining signal-specific data and QC status."""
        if not signals:
            return ()
        prepared = {}
        for name, value in signals.items():
            if not isinstance(name, str) or not name:
                raise ValueError("Signal mapping keys must be nonempty names")
            source = value.source if isinstance(value, ProcessedSignal) else value
            history = (
                value.processing_history if isinstance(value, ProcessedSignal) else ()
            )
            quality_metadata = (
                dict(value.quality_metadata) if isinstance(value, ProcessedSignal) else {}
            )
            if validity_masks is not None and name in validity_masks:
                history = (*history, "validity_mask=explicit")
                quality_metadata["additional_validity_mask"] = "explicit"
            finite = np.isfinite(source.values)
            finite = finite if finite.ndim == 1 else np.all(
                finite, axis=tuple(range(1, finite.ndim))
            )
            if isinstance(value, ProcessedSignal):
                selected = value.selection_mask.copy()
                valid = value.validity_mask.copy()
            else:
                selected = np.ones(source.n_samples, dtype=bool)
                valid = finite
            if validity_masks is not None and name in validity_masks:
                external = self._validate_mask(
                    validity_masks[name], source.n_samples, f"validity_masks[{name!r}]"
                )
                valid &= external
            selected.setflags(write=False)
            valid.setflags(write=False)
            prepared[name] = (source, selected, valid, history, quality_metadata)

        extent = self._time_extent(tuple(item[0] for item in prepared.values()))
        if extent is None:
            return ()
        first_time, last_time = extent
        start = (
            float(self.config.start_seconds)
            if self.config.start_seconds is not None else first_time
        )
        end = float(self.config.end_seconds) if self.config.end_seconds is not None else last_time
        if start >= end:
            raise ValueError("Window generation start must precede end")

        windows = []
        index = 0
        while True:
            window_start = start + index * self.config.step_seconds
            if window_start >= end - self.config.boundary_tolerance_seconds:
                break
            window_end = min(window_start + self.config.duration_seconds, end)
            if window_end <= window_start:
                break
            stage, coverage, unannotated, stage_status, stage_reason = self._stage_assignment(
                psg_labels, window_start, window_end
            )
            signal_windows = {
                name: self._signal_window(
                    source, selected, valid, name, window_start, window_end,
                    history, quality_metadata,
                )
                for name, (source, selected, valid, history, quality_metadata)
                in prepared.items()
            }
            windows.append(AnalysisWindow(
                start=window_start,
                end=window_end,
                patient_id=patient_id,
                recording_id=recording_id,
                stage=stage,
                stage_coverage=coverage,
                unannotated_stage_coverage=unannotated,
                stage_status=stage_status,
                stage_rejection_reason=stage_reason,
                signals=signal_windows,
            ))
            index += 1
        return tuple(windows)

    def _time_extent(self, signals: tuple[BaseSignal, ...]) -> tuple[float, float] | None:
        nonempty = [signal for signal in signals if signal.n_samples]
        if not nonempty:
            if self.config.start_seconds is not None and self.config.end_seconds is not None:
                return float(self.config.start_seconds), float(self.config.end_seconds)
            return None
        start = min(float(signal.timestamps[0]) for signal in nonempty)
        end = max(
            float(signal.timestamps[-1]) + self._sample_period(signal)
            for signal in nonempty
        )
        if self.config.start_seconds is not None:
            start = float(self.config.start_seconds)
        if self.config.end_seconds is not None:
            end = float(self.config.end_seconds)
        return start, end

    @staticmethod
    def _sample_period(signal: BaseSignal) -> float:
        rate = signal.storage_sampling_rate or signal.original_sampling_rate
        if rate is not None:
            return 1.0 / float(rate)
        if signal.n_samples > 1:
            deltas = np.diff(signal.timestamps)
            positive = deltas[deltas > 0]
            if len(positive):
                return float(np.median(positive))
        return float(np.nextafter(signal.timestamps[-1], np.inf) - signal.timestamps[-1])

    @staticmethod
    def _validate_mask(mask: np.ndarray, sample_count: int, name: str) -> np.ndarray:
        result = np.asarray(mask)
        if result.dtype.kind != "b" or result.shape != (sample_count,):
            raise ValueError(f"{name} must be a boolean mask with one entry per sample")
        return result

    def _signal_window(
        self,
        signal: BaseSignal,
        selected: np.ndarray,
        valid: np.ndarray,
        name: str,
        start: float,
        end: float,
        processing_history: tuple[str, ...] = (),
        quality_metadata: Mapping[str, object] | None = None,
    ) -> SignalWindow:
        timestamps = signal.timestamps
        left = int(np.searchsorted(timestamps, start, side="left"))
        right = int(np.searchsorted(timestamps, end, side="left"))
        row_indices = np.arange(left, right)
        selected_indices = row_indices[selected[row_indices]]
        period = self._optional_sample_period(signal)
        tolerance = self.config.boundary_tolerance_seconds
        incomplete_reasons = []
        if end - start < self.config.duration_seconds - tolerance:
            incomplete_reasons.append("short_final_window")
        if len(row_indices) == 0:
            incomplete_reasons.append("no_signal_samples")
        elif period is not None:
            if timestamps[row_indices[0]] - start > period + tolerance:
                incomplete_reasons.append("incomplete_start_coverage")
            if end - (timestamps[row_indices[-1]] + period) > tolerance:
                incomplete_reasons.append("incomplete_end_coverage")

        expected_rate = signal.storage_sampling_rate or signal.original_sampling_rate
        if expected_rate is None:
            expected_count = len(row_indices)
        else:
            expected_count = max(
                len(row_indices),
                int(ceil((end - start) * float(expected_rate) - tolerance * float(expected_rate))),
            )
        observed_count = len(selected_indices)
        valid_count = int(np.count_nonzero(valid[selected_indices]))
        valid_sample_percentage = (
            100.0 * valid_count / observed_count if observed_count else 0.0
        )
        grid_coverage = (
            min(100.0, 100.0 * valid_count / expected_count) if expected_count else 0.0
        )

        segment_starts = getattr(signal, "metadata", {}).get("segment_start_indices", ())
        segment_starts = {int(value) for value in segment_starts}
        if period is not None and len(row_indices) > 1:
            deltas = np.diff(timestamps[row_indices])
            for index, delta in enumerate(deltas, start=1):
                source_index = int(row_indices[index])
                if delta > 1.5 * period + tolerance or source_index in segment_starts:
                    incomplete_reasons.append("recording_discontinuity")
                    break

        runs = []
        if len(selected_indices):
            run_start = previous = int(selected_indices[0])
            for current_value in selected_indices[1:]:
                current = int(current_value)
                discontinuity = current != previous + 1
                if not discontinuity and period is not None:
                    discontinuity = (
                        timestamps[current] - timestamps[previous] > 1.5 * period + tolerance
                        or current in segment_starts
                    )
                if discontinuity:
                    runs.append((run_start, previous + 1))
                    run_start = current
                previous = current
            runs.append((run_start, previous + 1))
        segments = tuple(
            WindowDataSegment(signal, valid, first, stop) for first, stop in runs
        )

        independent_indices = self._independent_indices(signal, segments)
        independent_count = None if independent_indices is None else len(independent_indices)
        valid_independent = (
            None if independent_indices is None
            else int(np.count_nonzero(valid[independent_indices]))
        )
        independent_percentage = (
            None if not independent_count
            else 100.0 * valid_independent / independent_count
        )

        if valid_count == 0:
            reason = "no_valid_samples"
        elif self.config.minimum_valid_coverage is not None and (
            grid_coverage / 100.0 + 1e-12 < self.config.minimum_valid_coverage
        ):
            reason = "insufficient_valid_coverage"
        else:
            reason = None
        incomplete = bool(incomplete_reasons)
        if reason is None and incomplete and self.config.incomplete_policy == "reject":
            reason = "; ".join(dict.fromkeys(incomplete_reasons))
        if reason is not None:
            status, accepted = "rejected", False
        elif incomplete:
            status, accepted = "incomplete", True
        else:
            status, accepted = "accepted", True
        return SignalWindow(
            signal_name=name,
            signal_id=signal.signal_id,
            segments=segments,
            observed_sample_count=observed_count,
            valid_sample_count=valid_count,
            expected_grid_sample_count=expected_count,
            valid_sample_percentage=valid_sample_percentage,
            grid_row_coverage_percentage=grid_coverage,
            independent_observation_count=independent_count,
            valid_independent_observation_count=valid_independent,
            independent_observation_percentage=independent_percentage,
            status=status,
            accepted=accepted,
            incomplete=incomplete,
            incomplete_reason=(
                "; ".join(dict.fromkeys(incomplete_reasons)) if incomplete else None
            ),
            rejection_reason=reason,
            processing_history=processing_history,
            quality_metadata=quality_metadata or {},
        )

    @staticmethod
    def _optional_sample_period(signal: BaseSignal) -> float | None:
        rate = signal.storage_sampling_rate or signal.original_sampling_rate
        return None if rate is None else 1.0 / float(rate)

    @staticmethod
    def _independent_indices(
        signal: BaseSignal, segments: tuple[WindowDataSegment, ...]
    ) -> np.ndarray | None:
        if getattr(signal, "name", None) == "IBI" and getattr(
            signal, "representation", None
        ) == "grid_aligned":
            return None
        rate = signal.original_sampling_rate
        if rate is None:
            if getattr(signal, "representation", None) == "validated_beats":
                return np.concatenate([
                    np.arange(segment.start_index, segment.stop_index) for segment in segments
                ]) if segments else np.array([], dtype=int)
            return None
        period = 1.0 / float(rate)
        storage_rate = signal.storage_sampling_rate
        spacing_tolerance = (
            0.5 / float(storage_rate) if storage_rate is not None
            else period * 0.05
        )
        minimum_spacing = max(period * 0.5, period - spacing_tolerance)
        selected = []
        for segment in segments:
            indices = np.arange(segment.start_index, segment.stop_index)
            if not len(indices):
                continue
            representatives = [int(indices[0])]
            for index in indices[1:]:
                if (
                    segment.source.timestamps[index]
                    - segment.source.timestamps[representatives[-1]]
                    >= minimum_spacing
                ):
                    representatives.append(int(index))
            selected.extend(representatives)
        return np.asarray(selected, dtype=int)

    def _stage_assignment(
        self, labels: PSGLabels | None, start: float, end: float
    ) -> tuple[str | None, dict[str, float], float | None, str, str | None]:
        if labels is None:
            if self.config.allowed_stages is not None:
                return None, {}, None, "rejected", "PSG annotations are required for allowed_stages"
            return None, {}, None, "not_evaluated", None

        duration = end - start
        raw_intervals = labels.get_stages(start, end)
        raw_coverage = sum(item.end - item.start for item in raw_intervals)
        unannotated_seconds = max(0.0, duration - raw_coverage)
        coverage_seconds: dict[str, float] = {}
        if labels.config.epoch_origin_seconds is not None:
            stage_config = replace(
                labels.config,
                excluded_stages=frozenset(),
                unknown_stage_policy="allow",
            )
            cursor = start
            while cursor < end:
                _, epoch_end = labels.epoch_bounds(cursor, stage_config)
                piece_end = min(end, epoch_end)
                if piece_end <= cursor:
                    raise ValueError("PSG epoch boundaries do not advance across the window")
                stage = labels.get_epoch_stage(cursor, stage_config) or "Missing"
                coverage_seconds[stage] = coverage_seconds.get(stage, 0.0) + piece_end - cursor
                cursor = piece_end
        else:
            for interval in raw_intervals:
                coverage_seconds[interval.stage] = (
                    coverage_seconds.get(interval.stage, 0.0) + interval.end - interval.start
                )

        coverage = {stage: seconds / duration for stage, seconds in coverage_seconds.items()}
        missing_seconds = coverage_seconds.get("Missing", 0.0)
        known = {
            stage: seconds for stage, seconds in coverage_seconds.items()
            if stage != "Missing" and seconds > self.config.boundary_tolerance_seconds
        }
        policy = self.config.stage_assignment_policy
        allowed = (
            self.config.allowed_stages
            if self.config.allowed_stages is not None
            else STAGES - labels.config.excluded_stages
        )
        if allowed is not None and any(
            seconds > self.config.boundary_tolerance_seconds and stage not in allowed
            for stage, seconds in coverage_seconds.items()
            if stage != "Missing"
        ):
            return None, coverage, unannotated_seconds / duration, "rejected", "stage_not_allowed"

        if unannotated_seconds > self.config.boundary_tolerance_seconds:
            return None, coverage, unannotated_seconds / duration, "rejected", "insufficient_psg_coverage"
        if missing_seconds > self.config.boundary_tolerance_seconds:
            if labels.config.unknown_stage_policy != "allow":
                return None, coverage, unannotated_seconds / duration, "rejected", "insufficient_psg_coverage"
            return "Missing", coverage, unannotated_seconds / duration, "assigned", None

        if policy == "single_stage":
            if len(known) == 1 and isclose(
                next(iter(known.values())), duration, rel_tol=0.0,
                abs_tol=self.config.boundary_tolerance_seconds,
            ):
                stage = next(iter(known))
                return stage, coverage, unannotated_seconds / duration, "assigned", None
            reason = "multiple_stages_in_window" if len(known) > 1 else "insufficient_psg_coverage"
            return None, coverage, unannotated_seconds / duration, "rejected", reason

        if policy == "majority_stage":
            if not known:
                return None, coverage, unannotated_seconds / duration, "rejected", "no_known_stage"
            ranked = sorted(known.items(), key=lambda item: item[1], reverse=True)
            if len(ranked) > 1 and isclose(
                ranked[0][1], ranked[1][1], rel_tol=0.0,
                abs_tol=self.config.boundary_tolerance_seconds,
            ):
                return None, coverage, unannotated_seconds / duration, "rejected", "no_unique_majority"
            stage, seconds = ranked[0]
            fraction = seconds / duration
            if fraction < self.config.minimum_majority_coverage:
                return None, coverage, unannotated_seconds / duration, "rejected", "insufficient_majority_coverage"
            return stage, coverage, unannotated_seconds / duration, "assigned", None

        if not known:
            return None, coverage, unannotated_seconds / duration, "rejected", "no_known_stage"
        stage = "Mixed" if len(known) > 1 else next(iter(known))
        return stage, coverage, unannotated_seconds / duration, "assigned", None


def windows_to_dataframe(windows: tuple[AnalysisWindow, ...] | list[AnalysisWindow]) -> pd.DataFrame:
    """Summarize window metadata and per-signal coverage without embedding samples."""
    columns = [
        "window_index", "patient_id", "recording_id", "signal_name", "signal_id",
        "start", "end", "duration_seconds", "stage", "stage_coverage",
        "unannotated_stage_coverage", "observed_sample_count", "valid_sample_count",
        "valid_sample_percentage", "grid_row_coverage_percentage",
        "independent_observation_count", "valid_independent_observation_count",
        "independent_observation_percentage",
        "incomplete_reason", "processing_history", "quality_metadata", "status",
        "accepted", "rejection_reason",
    ]
    rows = []
    for window_index, window in enumerate(windows):
        if not window.signals:
            rows.append({
                "window_index": window_index,
                "patient_id": window.patient_id,
                "recording_id": window.recording_id,
                "signal_name": None,
                "signal_id": None,
                "start": window.start,
                "end": window.end,
                "duration_seconds": window.duration_seconds,
                "stage": window.stage,
                "stage_coverage": dict(window.stage_coverage),
                "unannotated_stage_coverage": window.unannotated_stage_coverage,
                "observed_sample_count": 0,
                "valid_sample_count": 0,
                "valid_sample_percentage": 0.0,
                "grid_row_coverage_percentage": 0.0,
                "independent_observation_count": None,
                "valid_independent_observation_count": None,
                "independent_observation_percentage": None,
                "incomplete_reason": None,
                "processing_history": (),
                "quality_metadata": {},
                "status": window.status,
                "accepted": window.accepted,
                "rejection_reason": window.rejection_reason,
            })
        for name, signal_window in window.signals.items():
            stage_rejected = window.stage_status == "rejected"
            rows.append({
                "window_index": window_index,
                "patient_id": window.patient_id,
                "recording_id": window.recording_id,
                "signal_name": name,
                "signal_id": signal_window.signal_id,
                "start": window.start,
                "end": window.end,
                "duration_seconds": window.duration_seconds,
                "stage": window.stage,
                "stage_coverage": dict(window.stage_coverage),
                "unannotated_stage_coverage": window.unannotated_stage_coverage,
                "observed_sample_count": signal_window.observed_sample_count,
                "valid_sample_count": signal_window.valid_sample_count,
                "valid_sample_percentage": signal_window.valid_sample_percentage,
                "grid_row_coverage_percentage": signal_window.grid_row_coverage_percentage,
                "independent_observation_count": signal_window.independent_observation_count,
                "valid_independent_observation_count":
                    signal_window.valid_independent_observation_count,
                "independent_observation_percentage":
                    signal_window.independent_observation_percentage,
                "incomplete_reason": signal_window.incomplete_reason,
                "processing_history": signal_window.processing_history,
                "quality_metadata": dict(signal_window.quality_metadata),
                "status": "rejected" if stage_rejected else signal_window.status,
                "accepted": window.stage_status != "rejected" and signal_window.accepted,
                "rejection_reason": (
                    window.stage_rejection_reason if stage_rejected
                    else signal_window.rejection_reason
                ),
            })
    return pd.DataFrame(rows, columns=columns)
