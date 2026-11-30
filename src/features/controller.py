"""Coordinate configured extractors for signals, windows, and selected segments."""

from collections.abc import Iterable
from dataclasses import replace
from numbers import Integral
from typing import Mapping

import numpy as np
import pandas as pd

from src.config import FeatureConfig
from src.features.base import BaseFeatureExtractor, FeatureInput
from src.features.extractors import (
    ACCFeatureExtractor, IBIDescriptiveFeatureExtractor, IBIHRVFeatureExtractor,
)
from src.features.results import FeatureResult, FeatureStatus, feature_results_to_dataframe
from src.features.statistical import StatisticalFeatureExtractor
from src.models.signals import BaseSignal
from src.processing.preprocessing import ProcessedSignal
from src.processing.windows import AnalysisWindow, SignalWindow


class FeatureExtractionController:
    """Run independently configured feature extractors on caller-selected data."""

    def __init__(
        self,
        config: FeatureConfig | None = None,
        extractors: Iterable[BaseFeatureExtractor] | None = None,
    ) -> None:
        self.config = config if config is not None else FeatureConfig()
        instances = tuple(extractors) if extractors is not None else (
            StatisticalFeatureExtractor(self.config),
            ACCFeatureExtractor(self.config),
            IBIDescriptiveFeatureExtractor(self.config),
            IBIHRVFeatureExtractor(self.config),
        )
        self.extractors = {extractor.name: extractor for extractor in instances}
        if len(self.extractors) != len(instances):
            raise ValueError("A controller may contain only one instance of each extractor")

    def extract_signal(
        self,
        signal: BaseSignal | ProcessedSignal,
        *,
        validity_mask: np.ndarray | None = None,
    ) -> tuple[FeatureResult, ...]:
        """Extract features from one signal, respecting its supplied QC mask."""
        if isinstance(signal, ProcessedSignal):
            if validity_mask is not None:
                raise ValueError("ProcessedSignal already carries a validity mask")
            results = self.extract_selected(
                signal.source,
                selection_mask=signal.selection_mask,
                validity_mask=signal.validity_mask,
            )
            return self._attach_quality_metadata(results, signal.quality_metadata)
        else:
            source = signal
        data = FeatureInput.from_signal(source)
        return self._extract_data(data, validity_mask)

    def extract_selected(
        self,
        signal: BaseSignal,
        *,
        selection_mask: np.ndarray,
        validity_mask: np.ndarray | None = None,
    ) -> tuple[FeatureResult, ...]:
        """Extract within selected source rows, retaining independent-observation coverage."""
        data = FeatureInput.from_signal(signal)
        selected = np.asarray(selection_mask)
        if selected.dtype.kind != "b" or selected.shape != (data.stored_rows,):
            raise ValueError("selection_mask must be boolean with one entry per stored row")
        valid = (
            np.ones(data.stored_rows, dtype=bool)
            if validity_mask is None else np.asarray(validity_mask)
        )
        if valid.dtype.kind != "b" or valid.shape != (data.stored_rows,):
            raise ValueError("validity_mask must be boolean with one entry per stored row")
        candidate_indices = data.candidate_indices(self.config)
        chosen = candidate_indices[selected[candidate_indices]]
        selected_ranges = self._selected_ranges(data, chosen, selected)
        finite = np.isfinite(signal.values)
        if finite.ndim > 1:
            finite = np.all(finite, axis=tuple(range(1, finite.ndim)))
        selected_data = FeatureInput(
            name=data.name,
            timestamps=data.timestamps[chosen],
            values=data.values[chosen],
            storage_sampling_rate=data.storage_sampling_rate,
            original_sampling_rate=data.original_sampling_rate,
            unit=data.unit,
            representation=data.representation,
            segment_ranges=selected_ranges,
            metadata=dict(data.metadata),
            observations_are_independent=True,
            represented_grid_rows=int(np.count_nonzero(selected)),
            represented_valid_grid_rows=int(np.count_nonzero(
                selected & valid & finite
            )),
        )
        return self._extract_data(selected_data, valid[chosen])

    @staticmethod
    def _selected_ranges(
        data: FeatureInput, chosen: np.ndarray, selected: np.ndarray
    ) -> tuple[tuple[int, int], ...]:
        if not len(chosen):
            return ()
        selection_prefix = np.r_[0, np.cumsum(~selected)]
        recording_boundaries = {
            start for start, _ in data.segment_ranges[1:]
        }
        period = (
            1.0 / data.original_sampling_rate
            if data.original_sampling_rate is not None
            else 1.0 / data.storage_sampling_rate
            if data.storage_sampling_rate is not None else None
        )
        starts = [0]
        for offset in range(1, len(chosen)):
            previous = int(chosen[offset - 1])
            current = int(chosen[offset])
            selection_gap = selection_prefix[current + 1] - selection_prefix[previous + 1] > 0
            recording_gap = any(previous < boundary <= current for boundary in recording_boundaries)
            time_gap = (
                period is not None
                and data.timestamps[current] - data.timestamps[previous] > 1.5 * period
            )
            if selection_gap or recording_gap or time_gap:
                starts.append(offset)
        stops = [*starts[1:], len(chosen)]
        return tuple(zip(starts, stops))

    def extract_segments(
        self,
        signal: BaseSignal | ProcessedSignal,
        segments: Iterable[tuple[int, int]] | None = None,
        *,
        validity_mask: np.ndarray | None = None,
    ) -> tuple[FeatureResult, ...]:
        """Summarize selected source segments without computing across their gaps.

        Distributional features can pool valid observations across segments.
        No temporal or successive-difference feature is calculated.
        """
        if "segment" not in self.config.output_levels:
            return ()
        if isinstance(signal, ProcessedSignal):
            source = signal.source
            if validity_mask is None:
                validity_mask = signal.validity_mask
            else:
                additional_mask = np.asarray(validity_mask)
                if (
                    additional_mask.dtype.kind != "b"
                    or additional_mask.shape != (source.n_samples,)
                ):
                    raise ValueError(
                        "validity_mask must be boolean with one entry per stored row"
                    )
                validity_mask = signal.validity_mask & additional_mask
            selected = signal.selection_mask.copy()
            original_selection = selected.copy()
        else:
            source = signal
            selected = np.ones(source.n_samples, dtype=bool)
            original_selection = None
        if segments is not None:
            selected[:] = False
            for start, stop in segments:
                if (
                    isinstance(start, bool) or isinstance(stop, bool)
                    or not isinstance(start, Integral) or not isinstance(stop, Integral)
                    or start < 0 or stop < start or stop > source.n_samples
                ):
                    raise ValueError("segments must contain valid half-open sample-index pairs")
                selected[start:stop] = True
            if original_selection is not None:
                selected &= original_selection
        if validity_mask is not None:
            mask = np.asarray(validity_mask)
            if mask.dtype.kind != "b" or mask.shape != (source.n_samples,):
                raise ValueError("validity_mask must be boolean with one entry per stored row")
        results = self.extract_selected(
            source, selection_mask=selected, validity_mask=validity_mask
        )
        return (
            self._attach_quality_metadata(results, signal.quality_metadata)
            if isinstance(signal, ProcessedSignal) else results
        )

    def extract_window(
        self, window: AnalysisWindow, *, window_index: int = 0
    ) -> pd.DataFrame:
        """Return one row per requested signal/extractor for an analysis window."""
        if "window" not in self.config.output_levels:
            return pd.DataFrame()
        rows = []
        present = {name.upper(): item for name, item in window.signals.items()}
        selected_names = self.config.enabled_signals | frozenset(present)
        for signal_name in sorted(selected_names):
            signal_window = present.get(signal_name)
            common = {
                "patient_id": window.patient_id,
                "recording_id": window.recording_id,
                "window_index": window_index,
                "window_start": window.start,
                "window_end": window.end,
                "window_duration_seconds": window.duration_seconds,
                "stage": window.stage,
                "stage_coverage": dict(window.stage_coverage),
                "stage_status": window.stage_status,
                "window_accepted": window.accepted,
            }
            if signal_name not in self.config.enabled_signals:
                continue
            if signal_window is None:
                results = self._skipped_signal(signal_name, "signal_unavailable_in_window")
                signal_status = "unavailable"
                signal_reason = "signal_unavailable_in_window"
            elif (
                (not window.accepted or not signal_window.accepted)
                and not self.config.include_rejected_windows
            ):
                reason = (
                    window.stage_rejection_reason if window.stage_status == "rejected"
                    else signal_window.rejection_reason or window.rejection_reason
                    or "window_rejected"
                )
                results = self._skipped_signal(
                    signal_name,
                    reason,
                    stored_rows=signal_window.observed_sample_count,
                    valid_grid_rows=signal_window.valid_sample_count,
                    candidate_observations=(
                        signal_window.independent_observation_count or 0
                    ),
                    valid_observations=(
                        signal_window.valid_independent_observation_count or 0
                    ),
                    valid_data_percentage=signal_window.independent_observation_percentage,
                )
                signal_status = signal_window.status
                signal_reason = reason
            else:
                results = self._extract_window_signal(signal_window)
                signal_status = signal_window.status
                signal_reason = signal_window.rejection_reason
            for result in results:
                rows.append(self._row(
                    result,
                    {
                        **common,
                        "signal_status": signal_status,
                        "signal_rejection_reason": signal_reason,
                        "signal_valid_samples": (
                            signal_window.valid_sample_count if signal_window is not None else 0
                        ),
                        "signal_valid_sample_percentage": (
                            signal_window.valid_sample_percentage
                            if signal_window is not None else 0.0
                        ),
                        "sampling_policy": self.config.resampling_policy,
                        "quality_processing_history": (
                            signal_window.processing_history if signal_window is not None else ()
                        ),
                        "quality_metadata": (
                            dict(signal_window.quality_metadata)
                            if signal_window is not None else {}
                        ),
                        "feature_settings": self._settings(),
                    },
                ))
        return pd.DataFrame(rows)

    def extract_windows(
        self, windows: Iterable[AnalysisWindow]
    ) -> pd.DataFrame:
        """Extract per-window features, preserving skipped and rejected statuses."""
        frames = [
            self.extract_window(window, window_index=index)
            for index, window in enumerate(windows)
        ]
        frames = [frame for frame in frames if not frame.empty]
        if not frames:
            return pd.DataFrame(columns=[
                "patient_id", "recording_id", "window_index", "window_start",
                "window_end", "stage", "signal_name", "extractor_name", "status",
            ])
        return pd.concat(frames, ignore_index=True, sort=False)

    def _extract_window_signal(
        self, signal_window: SignalWindow
    ) -> tuple[FeatureResult, ...]:
        segments = signal_window.segments
        if not segments:
            return self._skipped_signal(signal_window.signal_name, "no_signal_segments")
        sources = [segment.source for segment in segments]
        source = sources[0]
        if any(
            item.name != source.name or item.signal_id != source.signal_id for item in sources
        ):
            raise ValueError("Window segments must come from the same signal")
        timestamps = np.concatenate([segment.timestamps for segment in segments])
        values = np.concatenate([segment.values for segment in segments], axis=0)
        masks = np.concatenate([segment.validity_mask for segment in segments])
        ranges = []
        cursor = 0
        for segment in segments:
            stop = cursor + segment.stop_index - segment.start_index
            ranges.append((cursor, stop))
            cursor = stop
        data = FeatureInput(
            name=source.name,
            timestamps=timestamps,
            values=values,
            storage_sampling_rate=source.storage_sampling_rate,
            original_sampling_rate=source.original_sampling_rate,
            unit=source.unit,
            representation=getattr(source, "representation", None),
            segment_ranges=tuple(ranges),
            metadata=dict(source.metadata),
        )
        return self._extract_data(data, masks)

    def _extract_data(
        self, data: FeatureInput, validity_mask: np.ndarray | None
    ) -> tuple[FeatureResult, ...]:
        if data.name not in self.config.enabled_signals:
            return self._skipped_signal(
                data.name,
                "signal_disabled",
                stored_rows=data.stored_rows,
                valid_grid_rows=data.valid_grid_rows(validity_mask),
            )
        selected = [
            extractor for name, extractor in self.extractors.items()
            if name in self.config.enabled_extractors and extractor.supports(data.name)
        ]
        if not selected:
            return (FeatureResult(
                data.name,
                "none",
                FeatureStatus.SKIPPED,
                {},
                data.stored_rows,
                0,
                0,
                None,
                self._settings(),
                (
                    "ibi_extraction_disabled_or_unconfigured"
                    if data.name == "IBI" else "no_enabled_extractor_supports_signal"
                ),
                valid_grid_rows=data.valid_grid_rows(validity_mask),
            ),)
        return tuple(
            extractor.extract(data, validity_mask)
            for extractor in selected
        )

    def _skipped_signal(
        self,
        signal_name: str,
        reason: str,
        *,
        stored_rows: int = 0,
        valid_grid_rows: int = 0,
        candidate_observations: int = 0,
        valid_observations: int = 0,
        valid_data_percentage: float | None = None,
    ) -> tuple[FeatureResult, ...]:
        names = [
            name for name in sorted(self.config.enabled_extractors)
            if name in self.extractors
            and (
                not self.extractors[name].supported_signals
                or signal_name in self.extractors[name].supported_signals
            )
        ]
        if not names:
            names = ["none"]
        return tuple(FeatureResult(
            signal_name=signal_name,
            extractor_name=name,
            status=FeatureStatus.SKIPPED,
            features={},
            stored_rows=stored_rows,
            valid_grid_rows=valid_grid_rows,
            candidate_observations=candidate_observations,
            valid_observations=valid_observations,
            valid_data_percentage=valid_data_percentage,
            parameters=self._settings(),
            reason=reason,
        ) for name in names)

    def _settings(self) -> dict[str, object]:
        return {
            "enabled_signals": tuple(sorted(self.config.enabled_signals)),
            "enabled_extractors": tuple(sorted(self.config.enabled_extractors)),
            "statistics": self.config.statistics,
            "ddof": self.config.ddof,
            "resampling_policy": self.config.resampling_policy,
            "minimum_valid_observations": self.config.minimum_valid_observations,
            "minimum_valid_coverage": self.config.minimum_valid_coverage,
            "include_rejected_windows": self.config.include_rejected_windows,
            "output_levels": tuple(sorted(self.config.output_levels)),
            "stage_groups": {
                name: tuple(sorted(stages))
                for name, stages in self.config.stage_groups.items()
            },
            "feature_name_template": self.config.feature_name_template,
        }

    @staticmethod
    def _attach_quality_metadata(
        results: tuple[FeatureResult, ...], metadata: Mapping[str, object]
    ) -> tuple[FeatureResult, ...]:
        return tuple(
            replace(
                result,
                parameters={
                    **result.parameters,
                    "quality_metadata": dict(metadata),
                },
            )
            for result in results
        )

    def _row(
        self, result: FeatureResult, metadata: Mapping[str, object]
    ) -> dict[str, object]:
        return {
            **metadata,
            "signal_name": result.signal_name,
            "extractor_name": result.extractor_name,
            "status": result.status.value,
            "stored_rows": result.stored_rows,
            "valid_grid_rows": result.valid_grid_rows,
            "candidate_observations": result.candidate_observations,
            "valid_observations": result.valid_observations,
            "valid_data_percentage": result.valid_data_percentage,
            "reason": result.reason,
            "parameters": dict(result.parameters),
            **dict(result.features),
        }

    def extract_results_dataframe(
        self, results: Iterable[FeatureResult]
    ) -> pd.DataFrame:
        """Convert standalone results to a DataFrame with reproducibility settings."""
        return feature_results_to_dataframe(results, metadata={"settings": self._settings()})
