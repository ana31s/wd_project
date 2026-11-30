"""Configurable, non-destructive signal quality checks."""

from src.quality.base import QualityCheck
from src.quality.checks import (
    AbruptChangeCheck, FlatlineCheck, MissingValueCheck, RangeCheck, TimestampIntegrityCheck,
)
from src.quality.controller import QualityController
from src.quality.results import (
    QCInterval, QCStatus, QualityCheckResult, QualityReport, reports_to_dataframe,
)

__all__ = [
    "AbruptChangeCheck",
    "FlatlineCheck",
    "MissingValueCheck",
    "QCInterval",
    "QCStatus",
    "QualityCheck",
    "QualityCheckResult",
    "QualityController",
    "QualityReport",
    "RangeCheck",
    "TimestampIntegrityCheck",
    "reports_to_dataframe",
]
