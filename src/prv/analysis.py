"""BVP peak detection, pulse-interval QC, windowing, and PRV features."""

from dataclasses import dataclass
from math import isfinite, sqrt
from typing import Literal, Mapping

import numpy as np
import pandas as pd

from src.prv.segments import BVPContinuousSegment

SuspiciousPolicy = Literal[
    "sdnn_include_rmssd_skip",
    "exclude_both_features",
    "include_both",
]

PEAK_COLUMNS = (
    "participant_id", "segment_id", "peak_id", "peak_index",
    "source_sample_index", "segment_sample_index", "timestamp_s",
    "bvp_amplitude",
)
PPI_COLUMNS = (
    "participant_id", "segment_id", "ppi_id", "ppi_index",
    "start_peak_id", "end_peak_id", "start_s", "end_s", "midpoint_s",
    "ppi_ms",
)
WINDOW_COLUMNS = (
    "participant_id", "segment_id", "window_id", "window_index",
    "start_s", "end_s", "duration_s", "eligible", "window_status",
    "window_accepted", "rejection_reasons", "total_ppi_count",
    "valid_ppi_count", "suspicious_ppi_count", "invalid_ppi_count",
    "suspicious_or_invalid_percentage", "rmssd_ms", "sdnn_ms",
    "rmssd_reason", "sdnn_reason",
)


@dataclass(frozen=True)
class PeakDetectionConfig:
    clean_method: str = "elgendi"
    peak_method: str = "elgendi"
    correct_artifacts: bool = False
    minimum_segment_seconds: float = 10.0

    def __post_init__(self) -> None:
        if not self.clean_method or not self.peak_method:
            raise ValueError("Peak cleaning and detection methods must be nonempty")
        if not isinstance(self.correct_artifacts, bool):
            raise ValueError("correct_artifacts must be a boolean")
        if (
            isinstance(self.minimum_segment_seconds, bool)
            or not isinstance(self.minimum_segment_seconds, (int, float))
            or not isfinite(self.minimum_segment_seconds)
            or self.minimum_segment_seconds <= 0
        ):
            raise ValueError("minimum_segment_seconds must be finite and positive")


@dataclass(frozen=True)
class PPIQualityConfig:
    minimum_ppi_ms: float = 300.0
    maximum_ppi_ms: float = 2000.0
    relative_change_fraction: float | None = 0.25
    minimum_valid_intervals: int = 2
    maximum_suspicious_or_invalid_fraction: float = 0.25
    minimum_rmssd_pairs: int = 2
    suspicious_policy: SuspiciousPolicy = "sdnn_include_rmssd_skip"

    def __post_init__(self) -> None:
        for name in ("minimum_ppi_ms", "maximum_ppi_ms"):
            value = getattr(self, name)
            if (
                isinstance(value, bool) or not isinstance(value, (int, float))
                or not isfinite(value) or value <= 0
            ):
                raise ValueError(f"{name} must be finite and positive")
        if self.minimum_ppi_ms >= self.maximum_ppi_ms:
            raise ValueError("minimum_ppi_ms must be below maximum_ppi_ms")
        if self.relative_change_fraction is not None and (
            isinstance(self.relative_change_fraction, bool)
            or not isinstance(self.relative_change_fraction, (int, float))
            or not isfinite(self.relative_change_fraction)
            or self.relative_change_fraction <= 0
        ):
            raise ValueError("relative_change_fraction must be positive or None")
        for name in ("minimum_valid_intervals", "minimum_rmssd_pairs"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        fraction = self.maximum_suspicious_or_invalid_fraction
        if (
            isinstance(fraction, bool) or not isinstance(fraction, (int, float))
            or not isfinite(fraction) or not 0 <= fraction <= 1
        ):
            raise ValueError(
                "maximum_suspicious_or_invalid_fraction must be between zero and one"
            )
        if self.suspicious_policy not in {
            "sdnn_include_rmssd_skip", "exclude_both_features", "include_both",
        }:
            raise ValueError("Unknown suspicious PPI feature policy")


@dataclass(frozen=True)
class PRVWindowConfig:
    duration_seconds: float = 300.0
    boundary_tolerance_seconds: float = 1e-8

    def __post_init__(self) -> None:
        if (
            isinstance(self.duration_seconds, bool)
            or not isinstance(self.duration_seconds, (int, float))
            or not isfinite(self.duration_seconds)
            or self.duration_seconds <= 0
        ):
            raise ValueError("duration_seconds must be finite and positive")
        if (
            isinstance(self.boundary_tolerance_seconds, bool)
            or not isinstance(self.boundary_tolerance_seconds, (int, float))
            or not isfinite(self.boundary_tolerance_seconds)
            or self.boundary_tolerance_seconds < 0
        ):
            raise ValueError("boundary_tolerance_seconds must be finite and nonnegative")


@dataclass(frozen=True)
class PeakDetectionResult:
    participant_id: str
    segment_id: str
    status: str
    reason: str | None
    peak_table: pd.DataFrame
    ppi_table: pd.DataFrame
    cleaned_values: np.ndarray | None = None


@dataclass(frozen=True)
class PRVWindow:
    participant_id: str
    segment_id: str
    window_id: str
    window_index: int
    start_s: float
    end_s: float
    eligible: bool
    unavailable_reason: str | None = None

    @property
    def duration_seconds(self) -> float:
        return self.end_s - self.start_s


class BVPPeakDetector:
    """Detect pulse peaks in one already-segmented BVP trace."""

    def __init__(self, config: PeakDetectionConfig | None = None) -> None:
        self.config = config if config is not None else PeakDetectionConfig()

    def detect(self, segment: BVPContinuousSegment) -> PeakDetectionResult:
        if segment.duration_seconds < self.config.minimum_segment_seconds:
            return self._skipped(segment, "segment_too_short")
        try:
            import neurokit2 as nk
        except ImportError as exc:
            raise RuntimeError(
                "BVP peak detection requires NeuroKit2; install project requirements"
            ) from exc

        sampling_rate = segment.sampling_rate_hz
        if not isfinite(sampling_rate) or sampling_rate <= 0:
            raise ValueError("BVP segment must have a positive sampling rate")
        values = np.asarray(segment.values, dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError("Peak detection requires finite continuous BVP samples")
        cleaned = np.asarray(nk.ppg_clean(
            values,
            sampling_rate=sampling_rate,
            method=self.config.clean_method,
        ), dtype=np.float64)
        _, info = nk.ppg_peaks(
            cleaned,
            sampling_rate=sampling_rate,
            method=self.config.peak_method,
            correct_artifacts=self.config.correct_artifacts,
        )
        peak_indices = np.asarray(info.get("PPG_Peaks", ()), dtype=np.int64)
        if peak_indices.ndim != 1 or np.any(peak_indices < 0) or np.any(
            peak_indices >= segment.n_samples
        ):
            raise ValueError("NeuroKit2 returned invalid BVP peak indices")
        if len(peak_indices) > 1 and np.any(np.diff(peak_indices) <= 0):
            raise ValueError("NeuroKit2 peak indices must be unique and increasing")
        peak_rows = []
        for index, local_index in enumerate(peak_indices):
            local = int(local_index)
            peak_rows.append({
                "participant_id": segment.participant_id,
                "segment_id": segment.segment_id,
                "peak_id": f"{segment.segment_id}:peak:{index:06d}",
                "peak_index": index,
                "source_sample_index": int(segment.source_indices[local]),
                "segment_sample_index": local,
                "timestamp_s": float(segment.timestamps[local]),
                "bvp_amplitude": float(segment.values[local]),
            })
        peak_table = pd.DataFrame(peak_rows, columns=PEAK_COLUMNS)
        ppi_rows = []
        for index in range(max(0, len(peak_rows) - 1)):
            first, second = peak_rows[index:index + 2]
            start_s = first["timestamp_s"]
            end_s = second["timestamp_s"]
            ppi_rows.append({
                "participant_id": segment.participant_id,
                "segment_id": segment.segment_id,
                "ppi_id": f"{segment.segment_id}:ppi:{index:06d}",
                "ppi_index": index,
                "start_peak_id": first["peak_id"],
                "end_peak_id": second["peak_id"],
                "start_s": start_s,
                "end_s": end_s,
                "midpoint_s": (start_s + end_s) / 2.0,
                "ppi_ms": (end_s - start_s) * 1000.0,
            })
        cleaned.setflags(write=False)
        return PeakDetectionResult(
            participant_id=segment.participant_id,
            segment_id=segment.segment_id,
            status="detected" if len(peak_rows) >= 2 else "insufficient_peaks",
            reason=None if len(peak_rows) >= 2 else "fewer_than_two_peaks",
            peak_table=peak_table,
            ppi_table=pd.DataFrame(ppi_rows, columns=PPI_COLUMNS),
            cleaned_values=cleaned,
        )

    @staticmethod
    def _skipped(segment: BVPContinuousSegment, reason: str) -> PeakDetectionResult:
        return PeakDetectionResult(
            participant_id=segment.participant_id,
            segment_id=segment.segment_id,
            status="skipped",
            reason=reason,
            peak_table=pd.DataFrame(columns=PEAK_COLUMNS),
            ppi_table=pd.DataFrame(columns=PPI_COLUMNS),
        )


class PPIQualityController:
    """Flag implausible and abrupt neighboring pulse intervals."""

    def __init__(self, config: PPIQualityConfig | None = None) -> None:
        self.config = config if config is not None else PPIQualityConfig()

    def assess(self, ppi_table: pd.DataFrame) -> pd.DataFrame:
        required = {
            "participant_id", "segment_id", "ppi_id", "ppi_index",
            "start_peak_id", "end_peak_id", "ppi_ms",
        }
        missing = required.difference(ppi_table.columns)
        if missing:
            raise ValueError(f"PPI table is missing columns: {sorted(missing)}")
        result = ppi_table.copy().reset_index(drop=True)
        result["ppi_ms"] = pd.to_numeric(result["ppi_ms"], errors="coerce")
        statuses = np.full(len(result), "valid", dtype=object)
        reasons: list[list[str]] = [[] for _ in range(len(result))]
        values = result["ppi_ms"].to_numpy(dtype=float)
        for index, value in enumerate(values):
            if not np.isfinite(value):
                statuses[index] = "invalid"
                reasons[index].append("non_finite_ppi")
            elif value < self.config.minimum_ppi_ms:
                statuses[index] = "invalid"
                reasons[index].append("below_minimum_ppi")
            elif value > self.config.maximum_ppi_ms:
                statuses[index] = "invalid"
                reasons[index].append("above_maximum_ppi")

        if self.config.relative_change_fraction is not None:
            for _, group in result.groupby(
                ["participant_id", "segment_id"], sort=False, dropna=False
            ):
                ordered = group.sort_values("ppi_index", kind="stable")
                indices = ordered.index.to_numpy(dtype=int)
                for left, right in zip(indices[:-1], indices[1:]):
                    consecutive = (
                        int(result.at[right, "ppi_index"])
                        == int(result.at[left, "ppi_index"]) + 1
                        and result.at[left, "end_peak_id"]
                        == result.at[right, "start_peak_id"]
                    )
                    if not consecutive or statuses[left] == "invalid" or statuses[right] == "invalid":
                        continue
                    first, second = values[left], values[right]
                    relative_change = abs(second - first) / ((second + first) / 2.0)
                    if relative_change > self.config.relative_change_fraction:
                        for flagged in (left, right):
                            if statuses[flagged] == "valid":
                                statuses[flagged] = "suspicious"
                            reasons[flagged].append("large_neighboring_relative_change")

        result["quality_status"] = statuses
        result["qc_reasons"] = [";".join(dict.fromkeys(items)) for items in reasons]
        result["assigned_window_id"] = pd.Series(
            [None] * len(result), dtype="object"
        )
        return result

    def evaluate_window(
        self,
        window: PRVWindow,
        ppi_table: pd.DataFrame,
    ) -> dict[str, object]:
        if not window.eligible:
            return self._window_result(
                window, "unavailable", False,
                [window.unavailable_reason or "incomplete_prv_window"], 0, 0, 0, 0,
                np.nan,
            )
        selected = ppi_table.loc[
            ppi_table["assigned_window_id"].eq(window.window_id)
        ] if not ppi_table.empty else ppi_table
        counts = selected["quality_status"].value_counts() if not selected.empty else {}
        total = len(selected)
        valid = int(counts.get("valid", 0))
        suspicious = int(counts.get("suspicious", 0))
        invalid = int(counts.get("invalid", 0))
        flagged_pct = (
            100.0 * (suspicious + invalid) / total if total else np.nan
        )
        reasons = []
        if total == 0:
            reasons.append("no_ppi_intervals")
        if valid < self.config.minimum_valid_intervals:
            reasons.append("insufficient_valid_ppi")
        if total and (
            (suspicious + invalid) / total
            > self.config.maximum_suspicious_or_invalid_fraction
        ):
            reasons.append("excessive_suspicious_or_invalid_ppi")
        accepted = not reasons
        return self._window_result(
            window,
            "accepted" if accepted else "rejected",
            accepted,
            reasons,
            total,
            valid,
            suspicious,
            invalid,
            flagged_pct,
        )

    @staticmethod
    def _window_result(
        window: PRVWindow,
        status: str,
        accepted: bool,
        reasons: list[str],
        total: int,
        valid: int,
        suspicious: int,
        invalid: int,
        flagged_pct: float,
    ) -> dict[str, object]:
        return {
            "participant_id": window.participant_id,
            "segment_id": window.segment_id,
            "window_id": window.window_id,
            "window_index": window.window_index,
            "start_s": window.start_s,
            "end_s": window.end_s,
            "duration_s": window.duration_seconds,
            "eligible": window.eligible,
            "window_status": status,
            "window_accepted": accepted,
            "rejection_reasons": ";".join(reasons),
            "total_ppi_count": total,
            "valid_ppi_count": valid,
            "suspicious_ppi_count": suspicious,
            "invalid_ppi_count": invalid,
            "suspicious_or_invalid_percentage": flagged_pct,
        }


class PRVWindowGenerator:
    """Generate full non-overlapping windows and record unavailable tails."""

    def __init__(self, config: PRVWindowConfig | None = None) -> None:
        self.config = config if config is not None else PRVWindowConfig()

    def generate(self, segment: BVPContinuousSegment) -> tuple[PRVWindow, ...]:
        duration = self.config.duration_seconds
        total = segment.duration_seconds
        full_count = int(
            np.floor((total + self.config.boundary_tolerance_seconds) / duration)
        )
        windows = []
        for index in range(full_count):
            start = segment.start_s + index * duration
            windows.append(PRVWindow(
                participant_id=segment.participant_id,
                segment_id=segment.segment_id,
                window_id=f"{segment.segment_id}:prv:{index:05d}",
                window_index=index,
                start_s=start,
                end_s=start + duration,
                eligible=True,
            ))
        tail_start = segment.start_s + full_count * duration
        if segment.end_s - tail_start > self.config.boundary_tolerance_seconds:
            windows.append(PRVWindow(
                participant_id=segment.participant_id,
                segment_id=segment.segment_id,
                window_id=f"{segment.segment_id}:tail",
                window_index=full_count,
                start_s=tail_start,
                end_s=segment.end_s,
                eligible=False,
                unavailable_reason="trailing_segment_shorter_than_prv_window",
            ))
        return tuple(windows)

    @staticmethod
    def assign_intervals(
        ppi_table: pd.DataFrame,
        windows: tuple[PRVWindow, ...],
    ) -> pd.DataFrame:
        """Assign each PPI once using its midpoint in half-open PRV windows."""
        result = ppi_table.copy()
        if result.empty:
            result["assigned_window_id"] = pd.Series(dtype="object")
            return result
        assigned: list[str | None] = []
        complete_windows = [window for window in windows if window.eligible]
        by_segment: dict[str, list[PRVWindow]] = {}
        for window in complete_windows:
            by_segment.setdefault(window.segment_id, []).append(window)
        for row in result.itertuples(index=False):
            matching = [
                window for window in by_segment.get(row.segment_id, ())
                if window.start_s <= row.midpoint_s < window.end_s
            ]
            if len(matching) > 1:
                raise ValueError("A PPI midpoint was assigned to overlapping PRV windows")
            assigned.append(matching[0].window_id if matching else None)
        result["assigned_window_id"] = assigned
        return result


class PRVFeatureExtractor:
    """Compute SDNN and RMSSD without bridging excluded pulse intervals."""

    def __init__(self, config: PPIQualityConfig | None = None) -> None:
        self.config = config if config is not None else PPIQualityConfig()

    def extract(
        self,
        window_result: Mapping[str, object],
        assigned_ppis: pd.DataFrame,
    ) -> dict[str, object]:
        row = dict(window_result)
        if not bool(row["window_accepted"]):
            reason = str(row["rejection_reasons"] or row["window_status"])
            return self._features(row, np.nan, np.nan, reason, reason)

        ordered = assigned_ppis.sort_values("ppi_index", kind="stable")
        statuses = ordered["quality_status"].astype(str)
        if self.config.suspicious_policy == "exclude_both_features":
            sdnn_rows = ordered.loc[statuses.eq("valid")]
        else:
            sdnn_rows = ordered.loc[statuses.isin({"valid", "suspicious"})]
        sdnn_values = sdnn_rows["ppi_ms"].to_numpy(dtype=float)
        sdnn_reason = None
        if len(sdnn_values) < 2:
            sdnn = np.nan
            sdnn_reason = "insufficient_ppi_for_sample_sd"
        else:
            sdnn = float(np.std(sdnn_values, ddof=1))

        if self.config.suspicious_policy == "include_both":
            rmssd_rows = ordered.loc[statuses.isin({"valid", "suspicious"})]
        else:
            rmssd_rows = ordered.loc[statuses.eq("valid")]
        differences = []
        previous = None
        for current in rmssd_rows.itertuples(index=False):
            if previous is not None:
                is_consecutive = (
                    int(current.ppi_index) == int(previous.ppi_index) + 1
                    and current.start_peak_id == previous.end_peak_id
                    and current.segment_id == previous.segment_id
                )
                if is_consecutive:
                    differences.append(float(current.ppi_ms) - float(previous.ppi_ms))
            previous = current
        if len(differences) < self.config.minimum_rmssd_pairs:
            rmssd = np.nan
            rmssd_reason = "insufficient_consecutive_ppi_differences"
        else:
            rmssd = sqrt(float(np.mean(np.square(differences))))
            rmssd_reason = None
        return self._features(row, rmssd, sdnn, rmssd_reason, sdnn_reason)

    @staticmethod
    def _features(
        row: dict[str, object],
        rmssd: float,
        sdnn: float,
        rmssd_reason: str | None,
        sdnn_reason: str | None,
    ) -> dict[str, object]:
        return {
            **row,
            "rmssd_ms": rmssd,
            "sdnn_ms": sdnn,
            "rmssd_reason": rmssd_reason,
            "sdnn_reason": sdnn_reason,
        }


def detected_peak_tables(
    results: tuple[PeakDetectionResult, ...] | list[PeakDetectionResult],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    peaks = [result.peak_table for result in results if not result.peak_table.empty]
    ppis = [result.ppi_table for result in results if not result.ppi_table.empty]
    return (
        pd.concat(peaks, ignore_index=True) if peaks else pd.DataFrame(columns=PEAK_COLUMNS),
        pd.concat(ppis, ignore_index=True) if ppis else pd.DataFrame(columns=PPI_COLUMNS),
    )


def window_table(rows: list[Mapping[str, object]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=WINDOW_COLUMNS)
