"""Build continuous BVP segments from saved final-QC windows."""

from dataclasses import dataclass
from math import isclose, isfinite

import numpy as np
import pandas as pd

from src.models.signals import BaseSignal


@dataclass(frozen=True)
class BVPContinuousSegment:
    participant_id: str
    segment_id: str
    start_s: float
    end_s: float
    timestamps: np.ndarray
    values: np.ndarray
    source_indices: np.ndarray
    sampling_rate_hz: float
    qc_window_ids: tuple[str, ...]
    stages: tuple[str, ...]

    def __post_init__(self) -> None:
        timestamps = np.asarray(self.timestamps, dtype=np.float64)
        values = np.asarray(self.values, dtype=np.float64)
        indices = np.asarray(self.source_indices, dtype=np.int64)
        if (
            timestamps.ndim != 1
            or values.shape != timestamps.shape
            or indices.shape != timestamps.shape
            or not len(timestamps)
            or not np.isfinite(timestamps).all()
            or not np.isfinite(values).all()
            or np.any(np.diff(timestamps) <= 0)
            or np.any(np.diff(indices) != 1)
        ):
            raise ValueError("A BVP segment must contain finite, contiguous samples")
        if not isfinite(self.start_s) or not isfinite(self.end_s) or self.start_s >= self.end_s:
            raise ValueError("A BVP segment requires finite, increasing time bounds")
        if not isfinite(self.sampling_rate_hz) or self.sampling_rate_hz <= 0:
            raise ValueError("A BVP segment requires a positive sampling rate")
        for array in (timestamps, values, indices):
            array.setflags(write=False)
        object.__setattr__(self, "timestamps", timestamps)
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "source_indices", indices)
        object.__setattr__(self, "qc_window_ids", tuple(self.qc_window_ids))
        object.__setattr__(self, "stages", tuple(self.stages))

    @property
    def duration_seconds(self) -> float:
        return self.end_s - self.start_s

    @property
    def n_samples(self) -> int:
        return len(self.timestamps)


class BVPContinuousSegmentBuilder:
    """Join only adjacent, accepted 30-second BVP QC windows."""

    def __init__(
        self,
        *,
        qc_window_seconds: float = 30.0,
        adjacency_tolerance_seconds: float = 1e-6,
        timestamp_gap_factor: float = 1.5,
    ) -> None:
        if not isfinite(qc_window_seconds) or qc_window_seconds <= 0:
            raise ValueError("qc_window_seconds must be finite and positive")
        if not isfinite(adjacency_tolerance_seconds) or adjacency_tolerance_seconds < 0:
            raise ValueError("adjacency_tolerance_seconds must be finite and nonnegative")
        if not isfinite(timestamp_gap_factor) or timestamp_gap_factor <= 1:
            raise ValueError("timestamp_gap_factor must be finite and greater than one")
        self.qc_window_seconds = float(qc_window_seconds)
        self.adjacency_tolerance_seconds = float(adjacency_tolerance_seconds)
        self.timestamp_gap_factor = float(timestamp_gap_factor)

    def build(
        self,
        signal: BaseSignal,
        qc_windows: pd.DataFrame,
        *,
        participant_id: str,
    ) -> tuple[BVPContinuousSegment, ...]:
        if signal.name != "BVP":
            raise ValueError("BVPContinuousSegmentBuilder requires a BVP signal")
        required = {
            "patient_id", "window_id", "start_s", "end_s", "signal",
            "stage_eligible", "signal_accepted",
        }
        missing = required.difference(qc_windows.columns)
        if missing:
            raise ValueError(f"Saved QC windows are missing columns: {sorted(missing)}")
        patient_rows = qc_windows.loc[qc_windows["patient_id"].astype(str) == participant_id]
        if not patient_rows.empty and not patient_rows["signal"].astype(str).str.upper().eq("BVP").any():
            raise ValueError(f"Saved QC windows contain no BVP rows for {participant_id}")
        rows = patient_rows.loc[patient_rows["signal"].astype(str).str.upper() == "BVP"].copy()
        if rows.empty:
            return ()
        incomplete = (
            rows["incomplete"].map(_as_bool)
            if "incomplete" in rows else pd.Series(False, index=rows.index)
        )
        if "incomplete" in rows:
            accepted_incomplete = rows["signal_accepted"].map(_as_bool) & incomplete
            if accepted_incomplete.any():
                raise ValueError("Saved final QC marks an incomplete BVP window accepted")
        if rows["window_id"].duplicated().any():
            raise ValueError(f"Saved BVP QC window IDs are not unique for {participant_id}")
        rows["start_s"] = pd.to_numeric(rows["start_s"], errors="raise")
        rows["end_s"] = pd.to_numeric(rows["end_s"], errors="raise")
        if (
            not np.isfinite(rows[["start_s", "end_s"]].to_numpy(dtype=float)).all()
            or (rows["end_s"] <= rows["start_s"]).any()
        ):
            raise ValueError("Saved BVP QC window bounds must be finite and increasing")
        rows = rows.sort_values(["start_s", "end_s"], kind="stable")
        starts = rows["start_s"].to_numpy(dtype=float)
        ends = rows["end_s"].to_numpy(dtype=float)
        if np.any(starts[1:] < ends[:-1] - self.adjacency_tolerance_seconds):
            raise ValueError("Saved final BVP QC windows overlap")
        durations = ends - starts
        is_incomplete = incomplete.loc[rows.index].to_numpy(dtype=bool)
        complete_durations = durations[~is_incomplete]
        if not np.allclose(
            complete_durations,
            self.qc_window_seconds,
            rtol=0,
            atol=self.adjacency_tolerance_seconds,
        ):
            raise ValueError(
                f"Expected saved final BVP QC windows of {self.qc_window_seconds:g} seconds"
            )
        if is_incomplete.any():
            if np.any(durations[is_incomplete] > (
                self.qc_window_seconds + self.adjacency_tolerance_seconds
            )):
                raise ValueError(
                    "An incomplete BVP QC window cannot exceed "
                    f"{self.qc_window_seconds:g} seconds"
                )

        accepted = rows.loc[
            rows["stage_eligible"].map(_as_bool)
            & rows["signal_accepted"].map(_as_bool)
        ]
        if accepted.empty or not signal.n_samples:
            return ()
        period = _sample_period(signal)
        sampling_rate = signal.original_sampling_rate or signal.storage_sampling_rate
        if sampling_rate is None or sampling_rate <= 0:
            raise ValueError("BVP signal metadata must contain a positive sampling rate")
        pending: dict[str, object] | None = None
        assembled: list[dict[str, object]] = []
        prior_row: pd.Series | None = None

        for _, row in accepted.iterrows():
            left = int(np.searchsorted(signal.timestamps, float(row["start_s"]), side="left"))
            right = int(np.searchsorted(signal.timestamps, float(row["end_s"]), side="left"))
            finite = np.isfinite(signal.values[left:right])
            finite_indices = np.flatnonzero(finite) + left
            runs = _contiguous_runs(
                finite_indices,
                signal.timestamps,
                max_gap=self.timestamp_gap_factor * period,
            )
            window_id = str(row["window_id"])
            stage = str(row["stage"]) if "stage" in row and pd.notna(row["stage"]) else "Unknown"
            adjacent_window = (
                prior_row is not None
                and abs(float(row["start_s"]) - float(prior_row["end_s"]))
                <= self.adjacency_tolerance_seconds
            )
            for run_start, run_stop in runs:
                can_extend = (
                    pending is not None
                    and adjacent_window
                    and run_start == int(pending["stop"])
                    and signal.timestamps[run_start] - signal.timestamps[run_start - 1]
                    <= self.timestamp_gap_factor * period
                )
                if can_extend:
                    pending["stop"] = run_stop
                    _append_unique(pending["window_ids"], window_id)
                    _append_unique(pending["stages"], stage)
                else:
                    if pending is not None:
                        assembled.append(pending)
                    pending = {
                        "start": run_start,
                        "stop": run_stop,
                        "window_ids": [window_id],
                        "stages": [stage],
                    }
            if not runs and pending is not None:
                assembled.append(pending)
                pending = None
            prior_row = row
        if pending is not None:
            assembled.append(pending)

        result = []
        for index, item in enumerate(assembled):
            first = int(item["start"])
            stop = int(item["stop"])
            source_indices = np.arange(first, stop, dtype=np.int64)
            timestamps = signal.timestamps[first:stop].view()
            values = np.asarray(signal.values[first:stop], dtype=np.float64).view()
            result.append(BVPContinuousSegment(
                participant_id=participant_id,
                segment_id=f"{participant_id}-bvp-seg-{index:05d}",
                start_s=float(timestamps[0]),
                end_s=float(timestamps[-1] + period),
                timestamps=timestamps,
                values=values,
                source_indices=source_indices,
                sampling_rate_hz=float(sampling_rate),
                qc_window_ids=tuple(item["window_ids"]),
                stages=tuple(item["stages"]),
            ))
        return tuple(result)


def _as_bool(value: object) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if value in (0, 1):
        return bool(value)
    if isinstance(value, str) and value.strip().lower() in {"true", "false"}:
        return value.strip().lower() == "true"
    raise ValueError(f"Expected a saved boolean QC value, got {value!r}")


def _sample_period(signal: BaseSignal) -> float:
    rate = signal.storage_sampling_rate or signal.original_sampling_rate
    if rate is None or rate <= 0:
        raise ValueError("BVP signal metadata must contain a positive sampling rate")
    return 1.0 / float(rate)


def _contiguous_runs(
    indices: np.ndarray,
    timestamps: np.ndarray,
    *,
    max_gap: float,
) -> list[tuple[int, int]]:
    if not len(indices):
        return []
    split_points = np.flatnonzero(
        (np.diff(indices) != 1)
        | (np.diff(timestamps[indices]) > max_gap)
    ) + 1
    groups = np.split(indices, split_points)
    return [(int(group[0]), int(group[-1]) + 1) for group in groups if len(group)]


def _append_unique(items: list[str], value: str) -> None:
    if not items or items[-1] != value:
        items.append(value)
