"""Run configured QC checks on caller-selected signals."""

from collections.abc import Iterable

from src.config import QualityConfig
from src.models.recording import NightRecording
from src.models.signals import BaseSignal
from src.quality.base import QualityCheck
from src.quality.checks import (
    AbruptChangeCheck, FlatlineCheck, MissingValueCheck, RangeCheck, TimestampIntegrityCheck,
)
from src.quality.results import QualityCheckResult, QualityReport, QCStatus


class QualityController:
    def __init__(
        self,
        checks: Iterable[QualityCheck] | None = None,
        *,
        config: QualityConfig | None = None,
    ) -> None:
        self.config = QualityConfig() if config is None else config
        self.checks = tuple(checks) if checks is not None else (
            MissingValueCheck(),
            TimestampIntegrityCheck(),
            FlatlineCheck(),
            AbruptChangeCheck(),
            RangeCheck(),
        )
        names = [check.name for check in self.checks]
        if len(names) != len(set(names)):
            raise ValueError("A QualityController may contain only one instance of each check")

    def run(self, signal: BaseSignal) -> QualityReport:
        results = []
        enabled_checks = self.config.enabled_checks_for(signal.name)
        for check in self.checks:
            parameters = self.config.parameters_for(check.name, signal.name)
            if check.name not in enabled_checks:
                results.append(QualityCheckResult(
                    signal_name=signal.name,
                    check_name=check.name,
                    category=check.category,
                    status=QCStatus.SKIPPED,
                    sample_count=len(signal.timestamps),
                    evaluated_samples=0,
                    parameters=parameters,
                    reason="Disabled by QualityConfig",
                ))
            else:
                results.append(check.run(signal, parameters))
        signal_metadata = {
            "storage_sampling_rate": signal.storage_sampling_rate,
            "original_sampling_rate": signal.original_sampling_rate,
            "unit": signal.unit,
        }
        representation = getattr(signal, "representation", None)
        if representation is not None:
            signal_metadata["representation"] = representation
        return QualityReport(
            signal_name=signal.name,
            signal_id=signal.signal_id,
            sample_count=signal.n_samples,
            results=tuple(results),
            exclusionary_checks=self.config.exclusionary_checks_for(signal.name),
            signal_metadata=signal_metadata,
        )

    def run_many(self, signals: Iterable[BaseSignal]) -> tuple[QualityReport, ...]:
        """Evaluate only the signals explicitly supplied by the caller."""
        return tuple(self.run(signal) for signal in signals)

    def run_recording(
        self,
        recording: NightRecording,
        names: Iterable[str],
        *,
        interval: tuple[float, float] | None = None,
    ) -> tuple[QualityReport, ...]:
        """Load only requested recording channels through the Phase A interface."""
        signals = recording.get_signals(names, interval=interval)
        return self.run_many(signals.values())
