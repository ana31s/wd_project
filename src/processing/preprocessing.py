"""Non-destructive validity and interval/stage selection for wearable signals."""

from dataclasses import dataclass, field
from typing import Mapping

import numpy as np

from src.config import PreprocessingConfig
from src.models.psg_labels import PSGLabels
from src.models.signals import BaseSignal
from src.quality.results import QualityReport


def _readonly_mask(mask: np.ndarray, sample_count: int, name: str) -> np.ndarray:
    result = np.asarray(mask)
    if result.dtype.kind != "b" or result.shape != (sample_count,):
        raise ValueError(f"{name} must be a boolean mask with one entry per signal sample")
    result = result.copy()
    result.setflags(write=False)
    return result


def _finite_sample_mask(signal: BaseSignal) -> np.ndarray:
    finite = np.isfinite(signal.values)
    if finite.ndim == 1:
        return finite
    return np.all(finite, axis=tuple(range(1, finite.ndim)))


@dataclass(frozen=True)
class ProcessedSignal:
    """A source signal reference plus masks; no signal values are copied or changed."""

    source: BaseSignal
    original_missing_mask: np.ndarray
    original_invalid_mask: np.ndarray
    qc_validity_mask: np.ndarray
    interval_mask: np.ndarray
    stage_mask: np.ndarray
    validity_mask: np.ndarray
    processing_history: tuple[str, ...]
    quality_metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        count = self.source.n_samples
        for field_name in (
            "original_missing_mask", "original_invalid_mask", "qc_validity_mask", "interval_mask",
            "stage_mask", "validity_mask",
        ):
            object.__setattr__(
                self, field_name,
                _readonly_mask(getattr(self, field_name), count, field_name),
            )
        object.__setattr__(self, "processing_history", tuple(self.processing_history))
        object.__setattr__(self, "quality_metadata", dict(self.quality_metadata))

    @property
    def name(self) -> str:
        return self.source.name

    @property
    def timestamps(self) -> np.ndarray:
        view = self.source.timestamps.view()
        view.setflags(write=False)
        return view

    @property
    def values(self) -> np.ndarray:
        view = self.source.values.view()
        view.setflags(write=False)
        return view

    @property
    def n_samples(self) -> int:
        return self.source.n_samples

    @property
    def selection_mask(self) -> np.ndarray:
        selected = self.interval_mask & self.stage_mask
        selected.setflags(write=False)
        return selected

    def masked_values(self) -> np.ndarray:
        """Return a float copy with invalid rows set to NaN, retaining the time axis."""
        values = np.asarray(self.source.values, dtype=np.float64).copy()
        if values.ndim == 1:
            values[~self.validity_mask] = np.nan
        else:
            values[~self.validity_mask, :] = np.nan
        return values


class SignalPreprocessor:
    def __init__(self, config: PreprocessingConfig | None = None) -> None:
        self.config = PreprocessingConfig() if config is None else config

    def process(
        self,
        signal: BaseSignal,
        *,
        qc_report: QualityReport | None = None,
        qc_mask: np.ndarray | None = None,
        psg_labels: PSGLabels | None = None,
    ) -> ProcessedSignal:
        """Return masks and history without changing or copying the source signal."""
        if qc_report is not None and qc_mask is not None:
            raise ValueError("Provide either qc_report or qc_mask, not both")
        count = signal.n_samples
        timestamps = signal.timestamps
        history = list(signal.processing_history)
        finite_mask = _finite_sample_mask(signal)
        missing_values = np.isnan(signal.values)
        if missing_values.ndim > 1:
            missing_values = np.any(missing_values, axis=tuple(range(1, missing_values.ndim)))

        qc_validity = np.ones(count, dtype=bool)
        quality_metadata: dict[str, object] = {}
        if "qc_mask" in self.config.enabled_operations:
            if qc_mask is not None:
                qc_validity = _readonly_mask(qc_mask, count, "qc_mask").copy()
                history.append("qc_mask(source=explicit)")
                quality_metadata = {"source": "explicit_mask"}
            elif qc_report is not None:
                if (
                    qc_report.signal_name != signal.name
                    or qc_report.sample_count != count
                    or (
                        qc_report.signal_id is not None
                        and qc_report.signal_id != signal.signal_id
                    )
                ):
                    raise ValueError("QC report does not match the signal identity and samples")
                exclusions = self.config.exclusionary_checks
                if exclusions is None:
                    exclusions = qc_report.exclusionary_checks
                quality_metadata = {
                    "exclusionary_checks": tuple(sorted(exclusions or ())),
                    "checks": {
                        result.check_name: {
                            "status": result.status.value,
                            "parameters": dict(result.parameters),
                        }
                        for result in qc_report.results
                    },
                }
                if exclusions:
                    combined = qc_report.combined_validity_mask(exclusions)
                    if combined is None:
                        raise ValueError(
                            "QC validity mask is unavailable because an exclusionary check "
                            "was skipped or missing"
                        )
                    qc_validity = _readonly_mask(combined, count, "QC validity mask").copy()
                history.append(f"qc_mask(checks={','.join(sorted(exclusions)) or 'none'})")

        interval_mask = np.ones(count, dtype=bool)
        if (
            "interval_selection" in self.config.enabled_operations
            and (
                self.config.start_seconds is not None
                or self.config.end_seconds is not None
            )
        ):
            if count:
                start = (
                    float(self.config.start_seconds)
                    if self.config.start_seconds is not None else float(timestamps[0])
                )
                end = (
                    float(self.config.end_seconds)
                    if self.config.end_seconds is not None
                    else float(np.nextafter(timestamps[-1], np.inf))
                )
                interval_mask = (timestamps >= start) & (timestamps < end)
                history.append(f"interval_selection(start={start:g}, end={end:g})")
            else:
                history.append(
                    "interval_selection(start="
                    f"{self.config.start_seconds}, end={self.config.end_seconds})"
                )

        stage_mask = np.ones(count, dtype=bool)
        if (
            "stage_selection" in self.config.enabled_operations
            and self.config.selected_stages is not None
        ):
            if psg_labels is None:
                raise ValueError("PSGLabels are required for stage selection")
            stage_mask = np.zeros(count, dtype=bool)
            if count:
                end = float(np.nextafter(timestamps[-1], np.inf))
                for interval in psg_labels.get_stages(float(timestamps[0]), end):
                    if interval.stage in self.config.selected_stages:
                        left = int(np.searchsorted(timestamps, interval.start, side="left"))
                        right = int(np.searchsorted(timestamps, interval.end, side="left"))
                        stage_mask[left:right] = True
            history.append(
                f"stage_selection(stages={','.join(sorted(self.config.selected_stages))})"
            )

        validity = finite_mask & qc_validity & interval_mask & stage_mask
        return ProcessedSignal(
            source=signal,
            original_missing_mask=missing_values,
            original_invalid_mask=~finite_mask,
            qc_validity_mask=qc_validity,
            interval_mask=interval_mask,
            stage_mask=stage_mask,
            validity_mask=validity,
            processing_history=tuple(history),
            quality_metadata=quality_metadata,
        )
