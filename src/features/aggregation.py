"""Exact stage and patient summaries from source observations, not window means."""

from collections.abc import Mapping
from dataclasses import replace

import numpy as np
import pandas as pd

from src.config import FeatureConfig
from src.features.controller import FeatureExtractionController
from src.features.results import FeatureResult, FeatureStatus, FeatureTables
from src.models.psg_labels import PSGLabels
from src.models.signals import BaseSignal
from src.processing.preprocessing import ProcessedSignal
from src.processing.windows import AnalysisWindow


class FeatureAggregator:
    """Aggregate directly from each source observation exactly once.

    Window tables remain window-level output. Stage and patient summaries are
    computed from the supplied source signals, so overlap between windows can
    never duplicate observations in whole-sleep or stage-level statistics.
    """

    def __init__(
        self,
        config: FeatureConfig | None = None,
        controller: FeatureExtractionController | None = None,
    ) -> None:
        if config is None and controller is not None:
            config = controller.config
        self.config = config if config is not None else FeatureConfig()
        if controller is not None and controller.config != self.config:
            raise ValueError("FeatureAggregator and controller configurations must match")
        self.controller = controller or FeatureExtractionController(self.config)

    def aggregate_recording(
        self,
        signals: Mapping[str, BaseSignal | ProcessedSignal],
        *,
        patient_id: str | None,
        psg_labels: PSGLabels | None,
        recording_id: str | None = None,
        validity_masks: Mapping[str, np.ndarray] | None = None,
        windows: tuple[AnalysisWindow, ...] | list[AnalysisWindow] = (),
    ) -> FeatureTables:
        """Create segment-, window-, stage-, and patient-level tables for one recording."""
        supplied = {name.upper(): value for name, value in signals.items()}
        normalized_validity_masks = (
            {name.upper(): mask for name, mask in validity_masks.items()}
            if validity_masks is not None else None
        )
        segment_rows = (
            self._segment_rows(
                supplied, patient_id, recording_id, normalized_validity_masks
            )
            if "segment" in self.config.output_levels else []
        )
        if not {"stage", "patient"} & self.config.output_levels:
            return FeatureTables(
                window_features=(
                    self.controller.extract_windows(windows)
                    if "window" in self.config.output_levels else pd.DataFrame()
                ),
                stage_features=pd.DataFrame(),
                patient_features=pd.DataFrame(),
                settings=self._settings(),
                segment_features=pd.DataFrame(segment_rows),
            )
        stage_names = self._stage_names()
        stage_rows = []
        patient_row: dict[str, object] = {
            "patient_id": patient_id,
            "recording_id": recording_id,
            "missing_feature_reasons": {},
            "feature_settings": self._settings(),
            "quality_processing_history_by_signal": {},
            "quality_metadata_by_signal": {},
        }
        source_names = self.config.enabled_signals
        for signal_name in sorted(source_names):
            item = supplied.get(signal_name)
            if item is None:
                for stage_name, members in stage_names.items():
                    for result in self._unavailable_results(signal_name):
                        row = self._result_row(
                            result, patient_id, recording_id, stage_name, members,
                            "signal_unavailable",
                        )
                        stage_rows.append(row)
                        self._add_patient_features(patient_row, result, stage_name)
                    if stage_name != "R":
                        self._add_patient_coverage(
                            patient_row, signal_name, stage_name, None, None,
                            available=False,
                        )
                continue

            if isinstance(item, ProcessedSignal):
                source = item.source
                base_mask = item.validity_mask.copy()
                processing_history = item.processing_history
                quality_metadata = dict(item.quality_metadata)
            else:
                source = item
                processing_history = (
                    ("validity_mask=explicit",)
                    if normalized_validity_masks is not None
                    and signal_name in normalized_validity_masks else ()
                )
                quality_metadata = (
                    {"source": "explicit_validity_mask"}
                    if validity_masks is not None
                    and signal_name in normalized_validity_masks else {}
                )
                base_mask = np.isfinite(source.values)
                if base_mask.ndim > 1:
                    base_mask = np.all(base_mask, axis=tuple(range(1, base_mask.ndim)))
            if normalized_validity_masks is not None and signal_name in normalized_validity_masks:
                supplied_mask = np.asarray(normalized_validity_masks[signal_name])
                if supplied_mask.dtype.kind != "b" or supplied_mask.shape != (
                    source.n_samples,
                ):
                    raise ValueError(
                        f"validity_masks[{signal_name!r}] must be boolean with one entry per row"
                    )
                base_mask &= supplied_mask
                if isinstance(item, ProcessedSignal):
                    quality_metadata["additional_validity_mask"] = "explicit"
            patient_row["quality_processing_history_by_signal"][signal_name] = (
                processing_history
            )
            patient_row["quality_metadata_by_signal"][signal_name] = quality_metadata

            masks = self._masks_for_stages(source.timestamps, psg_labels)
            for stage_name, members in stage_names.items():
                stage_mask = masks.get(stage_name)
                if stage_mask is None:
                    results = self._unavailable_results(
                        signal_name,
                        "psg_annotations_unavailable" if psg_labels is None
                        else "no_observations_in_stage",
                    )
                    coverage_available = False
                elif not np.any(stage_mask):
                    results = self._unavailable_results(
                        signal_name, "no_valid_observations_in_stage"
                    )
                    coverage_available = True
                else:
                    results = self.controller.extract_selected(
                        source,
                        selection_mask=stage_mask,
                        validity_mask=base_mask,
                    )
                    coverage_available = True
                if stage_name != "R":
                    self._add_patient_coverage(
                        patient_row, signal_name, stage_name, results[0], source,
                        available=coverage_available,
                    )
                for result in results:
                    row = self._result_row(
                        result, patient_id, recording_id, stage_name, members,
                        result.reason,
                        processing_history,
                        quality_metadata,
                    )
                    stage_rows.append(row)
                    if stage_name != "R":
                        self._add_patient_features(patient_row, result, stage_name)

        patient_features = (
            pd.DataFrame([patient_row])
            if "patient" in self.config.output_levels else pd.DataFrame()
        )
        return FeatureTables(
            window_features=(
                self.controller.extract_windows(windows)
                if "window" in self.config.output_levels else pd.DataFrame()
            ),
            stage_features=(
                pd.DataFrame(stage_rows)
                if "stage" in self.config.output_levels else pd.DataFrame()
            ),
            patient_features=patient_features,
            settings=self._settings(),
            segment_features=pd.DataFrame(segment_rows),
        )

    def _segment_rows(
        self,
        signals: Mapping[str, BaseSignal | ProcessedSignal],
        patient_id: str | None,
        recording_id: str | None,
        validity_masks: Mapping[str, np.ndarray] | None,
    ) -> list[dict[str, object]]:
        """Pool distributional features across each signal's selected contiguous segments."""
        rows = []
        for signal_name in sorted(self.config.enabled_signals):
            item = signals.get(signal_name)
            additional_mask = (
                validity_masks.get(signal_name) if validity_masks is not None else None
            )
            if item is None:
                results = self._unavailable_results(signal_name)
                history: tuple[str, ...] = ()
                quality_metadata: Mapping[str, object] = {}
            else:
                results = self.controller.extract_segments(
                    item, validity_mask=additional_mask
                )
                if isinstance(item, ProcessedSignal):
                    history = item.processing_history
                    quality_metadata = dict(item.quality_metadata)
                    if additional_mask is not None:
                        quality_metadata = {
                            **quality_metadata,
                            "additional_validity_mask": "explicit",
                        }
                else:
                    history = (
                        ("validity_mask=explicit",)
                        if additional_mask is not None else ()
                    )
                    quality_metadata = (
                        {"source": "explicit_validity_mask"}
                        if additional_mask is not None else {}
                    )
            for result in results:
                rows.append({
                    "patient_id": patient_id,
                    "recording_id": recording_id,
                    "signal_name": result.signal_name,
                    "extractor_name": result.extractor_name,
                    "segment_scope": "selected_contiguous_segments",
                    "status": result.status.value,
                    "stored_rows": result.stored_rows,
                    "valid_grid_rows": result.valid_grid_rows,
                    "candidate_observations": result.candidate_observations,
                    "valid_observations": result.valid_observations,
                    "valid_data_percentage": result.valid_data_percentage,
                    "reason": result.reason,
                    "parameters": dict(result.parameters),
                    "quality_processing_history": history,
                    "quality_metadata": dict(quality_metadata),
                    **dict(result.features),
                })
        return rows

    def _stage_names(self) -> dict[str, frozenset[str]]:
        names = {
            stage: frozenset({stage}) for stage in ("W", "R", "N1", "N2", "N3")
        }
        names.update(self.config.stage_groups)
        return names

    def _masks_for_stages(
        self, timestamps: np.ndarray, labels: PSGLabels | None
    ) -> dict[str, np.ndarray]:
        if labels is None or not len(timestamps):
            return {}
        stage_codes = np.full(len(timestamps), "", dtype=object)
        query_end = float(np.nextafter(timestamps[-1], np.inf))
        for interval in labels.get_stages(float(timestamps[0]), query_end):
            left = int(np.searchsorted(timestamps, interval.start, side="left"))
            right = int(np.searchsorted(timestamps, interval.end, side="left"))
            stage_codes[left:right] = interval.stage
        stage_sets: dict[str, frozenset[str]] = {
            stage: frozenset({stage}) for stage in ("W", "R", "N1", "N2", "N3")
        }
        stage_sets.update(self.config.stage_groups)
        return {
            stage: np.isin(stage_codes, tuple(stages))
            for stage, stages in stage_sets.items()
        }

    def _result_row(
        self,
        result: FeatureResult,
        patient_id: str | None,
        recording_id: str | None,
        stage: str,
        members: frozenset[str],
        reason: str | None,
        processing_history: tuple[str, ...] = (),
        quality_metadata: Mapping[str, object] | None = None,
    ) -> dict[str, object]:
        return {
            "patient_id": patient_id,
            "recording_id": recording_id,
            "signal_name": result.signal_name,
            "extractor_name": result.extractor_name,
            "stage": stage,
            "stage_members": tuple(sorted(members)),
            "status": result.status.value,
            "stored_rows": result.stored_rows,
            "valid_grid_rows": result.valid_grid_rows,
            "candidate_observations": result.candidate_observations,
            "valid_observations": result.valid_observations,
            "valid_data_percentage": result.valid_data_percentage,
            "reason": reason,
            "parameters": dict(result.parameters),
            "feature_settings": self._settings(),
            "quality_processing_history": processing_history,
            "quality_metadata": dict(quality_metadata or {}),
            **{
                self._feature_name(result.signal_name, feature, stage): value
                for feature, value in result.features.items()
            },
        }

    def _add_patient_features(
        self, row: dict[str, object], result: FeatureResult, stage: str
    ) -> None:
        for feature, value in result.features.items():
            column = self._feature_name(result.signal_name, feature, stage)
            row[column] = value if result.status is FeatureStatus.EXTRACTED else np.nan
            if result.status is not FeatureStatus.EXTRACTED and result.reason:
                row["missing_feature_reasons"][column] = result.reason

    def _add_patient_coverage(
        self,
        row: dict[str, object],
        signal_name: str,
        stage: str,
        result: FeatureResult | None,
        source: BaseSignal | None,
        *,
        available: bool,
    ) -> None:
        if not available or result is None or source is None:
            values = {
                "valid_observation_count": None,
                "candidate_observation_count": None,
                "valid_coverage_fraction": None,
                "valid_analyzed_duration_seconds": None,
            }
        else:
            candidate_count = result.candidate_observations
            valid_count = result.valid_observations
            rate = self._analyzed_observation_rate(source)
            values = {
                "valid_observation_count": valid_count,
                "candidate_observation_count": candidate_count,
                "valid_coverage_fraction": (
                    valid_count / candidate_count if candidate_count else None
                ),
                "valid_analyzed_duration_seconds": (
                    valid_count / rate if rate is not None else None
                ),
            }
        for name, value in values.items():
            row[self._feature_name(signal_name, name, stage)] = value

    def _analyzed_observation_rate(self, source: BaseSignal) -> float | None:
        if (
            source.name == "IBI"
            and getattr(source, "representation", None) == "grid_aligned"
        ):
            return None
        if self.config.resampling_policy == "stored_grid":
            return source.storage_sampling_rate or source.original_sampling_rate
        return source.original_sampling_rate

    def _feature_name(self, signal: str, feature: str, stage: str) -> str:
        stage_aliases = {
            "R": "rem", "REM": "rem", "NREM": "nrem", "sleep": "sleep",
            "N1": "n1", "N2": "n2", "N3": "n3",
        }
        stage_name = stage_aliases.get(stage, stage.lower())
        return self.config.feature_name_template.format(
            signal=signal, feature=feature, stage=stage_name,
        )

    def _unavailable_results(
        self, signal_name: str, reason: str = "signal_unavailable"
    ) -> tuple[FeatureResult, ...]:
        results = self.controller._skipped_signal(signal_name, reason)
        return tuple(
            replace(
                result,
                features={
                    feature: float("nan")
                    for feature in self._expected_features(signal_name, result.extractor_name)
                },
                reason=reason,
            )
            for result in results
        )

    def _expected_features(self, signal: str, extractor: str) -> tuple[str, ...]:
        if extractor == "acc":
            return tuple(
                f"{axis}_{statistic}"
                for axis in ("X", "Y", "Z", "magnitude")
                for statistic in self.config.statistics
            )
        if extractor == "ibi_descriptive":
            return tuple(f"descriptive_{name}" for name in self.config.statistics)
        if extractor == "statistical":
            return self.config.statistics
        return ()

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
