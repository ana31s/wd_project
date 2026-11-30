"""Shared interface for independent, non-destructive quality checks."""

from abc import ABC, abstractmethod
from collections.abc import Mapping

from src.models.signals import BaseSignal
from src.quality.results import QualityCheckResult, QCStatus


class QualityCheck(ABC):
    name = "quality_check"
    category = "suspicious"

    @abstractmethod
    def run(
        self, signal: BaseSignal, config: Mapping[str, object] | None = None
    ) -> QualityCheckResult:
        """Evaluate one already-loaded signal without changing it."""

    def skipped(
        self,
        signal: BaseSignal,
        reason: str,
        parameters: Mapping[str, object] | None = None,
    ) -> QualityCheckResult:
        return QualityCheckResult(
            signal_name=signal.name,
            check_name=self.name,
            category=self.category,
            status=QCStatus.SKIPPED,
            sample_count=len(signal.timestamps),
            evaluated_samples=0,
            parameters={} if parameters is None else parameters,
            reason=reason,
        )
