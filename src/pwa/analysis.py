"""Measure raw BVP pulse amplitudes and detect local amplitude reductions."""

from collections import deque
from dataclasses import dataclass, field
from math import isfinite
from statistics import median

import numpy as np
import pandas as pd

from src.prv.segments import BVPContinuousSegment

BEAT_COLUMNS = (
    "participant_id", "segment_id", "beat_id", "peak_timestamp", "trough_timestamp",
    "peak_value", "trough_value", "pulse_amplitude", "amplitude_valid", "amplitude_qc_reasons",
)
EVENT_COLUMNS = (
    "participant_id", "segment_id", "event_id", "start_timestamp", "end_timestamp",
    "duration_s", "depth_pct", "number_of_beats", "baseline_amplitude",
)
PWA_FEATURE_COLUMNS = (
    "bvp_pwa_drop_index_per_hour",
    "bvp_pwa_drop_median_depth_pct",
    "bvp_pwa_drop_median_duration_s",
)


@dataclass(frozen=True)
class AmplitudeQCConfig:
    minimum_rise_s: float = 0.06
    maximum_rise_s: float = 0.60
    isolated_spike_ratio: float | None = 3.0

    def __post_init__(self) -> None:
        if not 0 < self.minimum_rise_s <= self.maximum_rise_s < float("inf"):
            raise ValueError("Rise times must be positive, finite, and ordered")
        if self.isolated_spike_ratio is not None and not 1 < self.isolated_spike_ratio < float("inf"):
            raise ValueError("isolated_spike_ratio must exceed one or be disabled with None")


@dataclass(frozen=True)
class DropDetectionConfig:
    baseline_window_s: float = 30.0
    minimum_baseline_beats: int = 8
    relative_drop_threshold: float = 0.30
    minimum_duration_s: float = 3.0
    maximum_duration_s: float | None = 60.0
    minimum_drop_beats: int = 5
    maximum_beat_gap_s: float = 2.0
    merge_gap_s: float = 0.0

    def __post_init__(self) -> None:
        positive = (self.baseline_window_s, self.minimum_duration_s, self.maximum_beat_gap_s)
        if not all(isfinite(value) and value > 0 for value in positive):
            raise ValueError("Baseline window, minimum duration, and beat gap must be positive")
        if not 0 < self.relative_drop_threshold < 1:
            raise ValueError("relative_drop_threshold must be between zero and one")
        if any(type(count) is not int or count < 2
               for count in (self.minimum_baseline_beats, self.minimum_drop_beats)):
            raise ValueError("Minimum beat counts must be integers of at least two")
        if self.maximum_duration_s is not None and not (
            self.minimum_duration_s <= self.maximum_duration_s < float("inf")
        ):
            raise ValueError("maximum_duration_s must be finite and at least minimum_duration_s")
        if not isfinite(self.merge_gap_s) or self.merge_gap_s < 0:
            raise ValueError("merge_gap_s must be finite and nonnegative")


@dataclass(frozen=True)
class PWAConfig:
    amplitude: AmplitudeQCConfig = field(default_factory=AmplitudeQCConfig)
    drop: DropDetectionConfig = field(default_factory=DropDetectionConfig)
    minimum_analyzable_s: float = 300.0
    minimum_coverage_fraction: float = 0.10

    def __post_init__(self) -> None:
        if not isfinite(self.minimum_analyzable_s) or self.minimum_analyzable_s < 0:
            raise ValueError("minimum_analyzable_s must be finite and nonnegative")
        if not 0 <= self.minimum_coverage_fraction <= 1:
            raise ValueError("minimum_coverage_fraction must be between zero and one")


def measure_amplitudes(
    segment: BVPContinuousSegment,
    peaks: pd.DataFrame,
    config: AmplitudeQCConfig = AmplitudeQCConfig(),
    *,
    maximum_beat_gap_s: float = DropDetectionConfig().maximum_beat_gap_s,
) -> pd.DataFrame:
    """Pair each cached peak with a raw trough in its bounded pre-peak interval."""
    if peaks.empty:
        return pd.DataFrame(columns=BEAT_COLUMNS)
    if not (peaks["segment_id"].eq(segment.segment_id).all()
            and peaks["participant_id"].eq(segment.participant_id).all()):
        raise ValueError("Peak rows do not match the BVP segment")
    times, values = segment.timestamps, segment.values
    local_indices = pd.to_numeric(peaks["segment_sample_index"], errors="raise").to_numpy()
    if not np.isfinite(local_indices).all():
        raise ValueError("Peak indices must be finite")
    indices = local_indices.astype(np.int64)
    if (
        not np.array_equal(local_indices, indices)
        or np.any(indices < 0) or np.any(indices >= len(times))
        or np.any(np.diff(indices) <= 0)
        or not np.array_equal(segment.source_indices[indices], peaks["source_sample_index"])
        or not np.array_equal(times[indices], peaks["timestamp_s"])
        or peaks["peak_id"].duplicated().any()
    ):
        raise ValueError("Peak indices or timestamps do not match the raw BVP segment")

    peak_times = times[indices]
    left_bounds = np.searchsorted(times, peak_times - config.maximum_rise_s)
    right_bounds = np.searchsorted(times, peak_times - config.minimum_rise_s, side="right")
    rows = []
    prior_peak = 0
    for beat_id, peak, left, right in zip(peaks["peak_id"], indices, left_bounds, right_bounds):
        left = max(left, prior_peak + 1)
        right = min(right, peak)
        trough = None
        amplitude = np.nan
        reason = ""
        if left >= right:
            reason = "missing_trough"
        else:
            # Pick the last occurrence of the minimum in case the raw trough is flat.
            trough = right - 1 - int(np.argmin(values[left:right][::-1]))
            amplitude = float(values[peak] - values[trough])
            if not isfinite(amplitude) or amplitude <= 0:
                reason = "nonpositive_or_nonfinite_amplitude"
            elif values[trough] > values[trough - 1] or values[trough] > values[trough + 1]:
                reason = "implausible_trough"
        rows.append((
            segment.participant_id, segment.segment_id, beat_id, times[peak],
            times[trough] if trough is not None else np.nan, values[peak],
            values[trough] if trough is not None else np.nan, amplitude, not reason, reason,
        ))
        prior_peak = peak

    beats = pd.DataFrame(rows, columns=BEAT_COLUMNS)
    ratio = config.isolated_spike_ratio
    if ratio is not None and len(beats) >= 3:
        amplitudes = beats["pulse_amplitude"].to_numpy()
        valid = beats["amplitude_valid"].to_numpy()
        gaps = np.diff(peak_times)
        spikes = np.flatnonzero(
            valid[:-2] & valid[1:-1] & valid[2:]
            & (gaps[:-1] <= maximum_beat_gap_s) & (gaps[1:] <= maximum_beat_gap_s)
            & (amplitudes[1:-1] > ratio * np.maximum(amplitudes[:-2], amplitudes[2:]))
        ) + 1
        beats.loc[spikes, ["amplitude_valid", "amplitude_qc_reasons"]] = (False, "isolated_high_spike")
    return beats


def detect_drops(
    beats: pd.DataFrame, config: DropDetectionConfig = DropDetectionConfig(),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return beat diagnostics and drop events, resetting at every invalid beat or gap."""
    measured = beats.copy().reset_index(drop=True)
    baseline = np.full(len(measured), np.nan)
    reduction = np.full(len(measured), np.nan)
    exposure = np.zeros(len(measured))
    event_rows = []
    for (participant_id, segment_id), group in measured.groupby(
        ["participant_id", "segment_id"], sort=False
    ):
        time = group["peak_timestamp"].to_numpy(dtype=float)
        amplitude = group["pulse_amplitude"].to_numpy(dtype=float)
        if not np.isfinite(time).all() or (np.diff(time) <= 0).any():
            raise ValueError("Beat timestamps must be finite and increasing within a segment")
        valid = group["amplitude_valid"].eq(True).fillna(False).to_numpy(dtype=bool)
        valid &= np.isfinite(amplitude) & (amplitude > 0)
        history = deque()
        frozen = None
        candidate = []
        pending = []
        segment_events = []

        def finish_pending() -> None:
            if pending:
                first, last = pending[0], pending[-1]
                indices = group.index[np.asarray(pending)]
                segment_events.append((
                    participant_id, segment_id, f"{segment_id}:pwa:{len(segment_events):06d}",
                    time[first], time[last], time[last] - time[first],
                    100 * np.max(reduction[indices]), len(pending), baseline[indices[0]],
                ))
                pending.clear()

        def finish_candidate() -> None:
            if len(candidate) < config.minimum_drop_beats:
                candidate.clear()
                return
            duration = time[candidate[-1]] - time[candidate[0]]
            maximum = config.maximum_duration_s or float("inf")
            if duration > maximum:
                finish_pending()
            elif duration >= config.minimum_duration_s:
                if pending and (
                    time[candidate[0]] - time[pending[-1]] > config.merge_gap_s
                    or time[candidate[-1]] - time[pending[0]] > maximum
                ):
                    finish_pending()
                pending.extend(candidate)
            candidate.clear()

        positions = group.index.to_numpy()
        for i, row in enumerate(positions):
            connected = i > 0 and valid[i - 1] and time[i] - time[i - 1] <= config.maximum_beat_gap_s
            if not connected or not valid[i]:
                finish_candidate()
                finish_pending()
                history.clear()
                frozen = None
            if not valid[i]:
                continue
            if frozen is None:
                while history and time[i] - history[0][0] > config.baseline_window_s:
                    history.popleft()
                if len(history) < config.minimum_baseline_beats:
                    finish_pending()
                    history.append((time[i], amplitude[i]))
                    continue
                reference = median(value for _, value in history)
            else:
                reference = frozen
            baseline[row] = reference
            reduction[row] = (reference - amplitude[i]) / reference
            if connected and np.isfinite(baseline[positions[i - 1]]):
                exposure[row] = time[i] - time[i - 1]
            if reduction[row] >= config.relative_drop_threshold:
                frozen = reference
                candidate.append(i)
            else:
                finish_candidate()
                frozen = None
                # Retain the pre-drop reference history during recovery.
                history.append((time[i], amplitude[i]))
        finish_candidate()
        finish_pending()
        event_rows.extend(segment_events)
    return measured.assign(
        baseline_amplitude=baseline, relative_drop=reduction, analyzable_seconds=exposure,
    ), pd.DataFrame(event_rows, columns=EVENT_COLUMNS)


def summarize_patient(
    patient_id: str, beats: pd.DataFrame, events: pd.DataFrame, eligible_seconds: float,
    config: PWAConfig,
) -> tuple[dict, dict]:
    """Pool events and exposure over eligible recording stages."""
    seconds = float(beats["analyzable_seconds"].sum())
    coverage = seconds / eligible_seconds if eligible_seconds else np.nan
    available = (seconds > 0 and seconds >= config.minimum_analyzable_s
                 and coverage >= config.minimum_coverage_fraction)
    invalid = int((~beats["amplitude_valid"].astype(bool)).sum())
    count = len(events)
    features = dict(zip(("patient_id", *PWA_FEATURE_COLUMNS), (
        patient_id, count * 3600 / seconds if available else np.nan,
        events["depth_pct"].median() if available and count else np.nan,
        events["duration_s"].median() if available and count else np.nan,
    )))
    diagnostics = {
        "patient_id": patient_id,
        "status": "ok" if available else "insufficient_coverage",
        "detected_pulses": len(beats),
        "valid_amplitudes": len(beats) - invalid,
        "invalid_amplitudes": invalid,
        "invalid_amplitude_pct": 100 * invalid / len(beats) if len(beats) else np.nan,
        "eligible_bvp_duration_s": eligible_seconds,
        "analyzable_duration_s": seconds,
        "analyzable_coverage_pct": 100 * coverage,
        "valid_continuous_segments": beats.loc[
            beats["analyzable_seconds"].gt(0), "segment_id"
        ].nunique(),
        "detected_drops": count,
    }
    return features, diagnostics


def merge_pwa_patient_features(
    patient_features: pd.DataFrame, pwa_features: pd.DataFrame, *, patient_id_column: str = "patient_id",
) -> pd.DataFrame:
    """Left-join PWA features while retaining patients without PWA results."""
    for frame in (patient_features, pwa_features):
        if frame[patient_id_column].isna().any() or frame[patient_id_column].duplicated().any():
            raise ValueError("Participant IDs must be nonmissing and unique")
    if set(PWA_FEATURE_COLUMNS).intersection(patient_features):
        raise ValueError("Patient feature table already contains PWA columns")
    return patient_features.merge(
        pwa_features[[patient_id_column, *PWA_FEATURE_COLUMNS]],
        on=patient_id_column, how="left", validate="one_to_one",
    )
