"""Structured, non-destructive signal quality results and summaries."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Iterable, Mapping

import numpy as np
import pandas as pd


class QCStatus(str, Enum):
    PASSED = "passed"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass(frozen=True)
class QCInterval:
    """A flagged time span or transition and its corresponding sample indices."""

    start: float | None
    end: float | None
    reason: str
    start_index: int | None = None
    end_index: int | None = None


@dataclass(frozen=True)
class QualityCheckResult:
    signal_name: str
    check_name: str
    category: str
    status: QCStatus
    sample_count: int
    evaluated_samples: int
    flagged_mask: np.ndarray | None = None
    validity_mask: np.ndarray | None = None
    flagged_intervals: tuple[QCInterval, ...] = ()
    metrics: Mapping[str, object] = field(default_factory=dict)
    parameters: Mapping[str, object] = field(default_factory=dict)
    reason: str | None = None

    def __post_init__(self) -> None:
        if self.sample_count < 0 or self.evaluated_samples < 0:
            raise ValueError("QC sample counts must be nonnegative")
        for field_name in ("flagged_mask", "validity_mask"):
            mask = getattr(self, field_name)
            if mask is not None:
                mask = np.asarray(mask, dtype=bool).copy()
                if mask.shape != (self.sample_count,):
                    raise ValueError(f"{field_name} must contain one entry per signal sample")
                mask.setflags(write=False)
                object.__setattr__(self, field_name, mask)
        if (
            self.flagged_mask is not None
            and self.validity_mask is not None
            and self.flagged_mask.shape != self.validity_mask.shape
        ):
            raise ValueError("QC masks must have matching shapes")
        object.__setattr__(self, "flagged_intervals", tuple(self.flagged_intervals))
        object.__setattr__(self, "metrics", dict(self.metrics))
        object.__setattr__(self, "parameters", dict(self.parameters))

    @property
    def flagged_samples(self) -> int:
        return int(np.count_nonzero(self.flagged_mask)) if self.flagged_mask is not None else 0

    @property
    def flagged_percentage(self) -> float | None:
        if self.evaluated_samples == 0:
            return None
        return 100.0 * self.flagged_samples / self.evaluated_samples


@dataclass(frozen=True)
class QualityReport:
    """All check results for one loaded signal."""

    signal_name: str
    signal_id: str | None
    sample_count: int
    results: tuple[QualityCheckResult, ...]
    exclusionary_checks: frozenset[str]
    signal_metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "results", tuple(self.results))
        object.__setattr__(self, "exclusionary_checks", frozenset(self.exclusionary_checks))
        object.__setattr__(self, "signal_metadata", dict(self.signal_metadata))

    def combined_validity_mask(
        self, exclusionary_checks: Iterable[str] | None = None
    ) -> np.ndarray | None:
        """Combine only requested masks; return None if an exclusion is unevaluated."""
        selected = self.exclusionary_checks if exclusionary_checks is None else frozenset(
            exclusionary_checks
        )
        available = {result.check_name for result in self.results}
        required = [result for result in self.results if result.check_name in selected]
        if not selected or not required or not selected <= available or any(
            result.status is QCStatus.SKIPPED or result.validity_mask is None
            for result in required
        ):
            return None
        combined = np.ones(self.sample_count, dtype=bool)
        for result in required:
            if result.validity_mask.shape != combined.shape:
                return None
            combined &= result.validity_mask
        combined.setflags(write=False)
        return combined

    def to_dataframe(self) -> pd.DataFrame:
        """Return one summary row per check, retaining diagnostic dictionaries."""
        rows = []
        for result in self.results:
            rows.append({
                "signal_name": result.signal_name,
                "signal_id": self.signal_id,
                "status": result.status.value,
                "check_name": result.check_name,
                "category": result.category,
                "evaluated_samples": result.evaluated_samples,
                "flagged_samples": result.flagged_samples,
                "flagged_percentage": result.flagged_percentage,
                "flagged_intervals": len(result.flagged_intervals),
                "metrics": dict(result.metrics),
                "parameters": dict(result.parameters),
                "reason": result.reason,
                "signal_metadata": dict(self.signal_metadata),
            })
        return pd.DataFrame(rows)


def reports_to_dataframe(
    reports: Iterable[QualityReport] | Mapping[str, QualityReport],
) -> pd.DataFrame:
    """Combine per-signal QC summaries into one table."""
    values = reports.values() if isinstance(reports, Mapping) else reports
    frames = [report.to_dataframe() for report in values]
    if not frames:
        return pd.DataFrame(columns=[
            "signal_name", "signal_id", "status", "check_name", "category",
            "evaluated_samples", "flagged_samples", "flagged_percentage",
            "flagged_intervals", "metrics", "parameters", "reason", "signal_metadata",
        ])
    return pd.concat(frames, ignore_index=True)
