"""Signal-specific extractors with conservative IBI handling."""

import numpy as np

from src.features.base import (
    BaseFeatureExtractor, FeatureInput, _observation_rows, _status,
)
from src.features.results import FeatureResult, FeatureStatus
from src.features.statistical import StatisticalFeatureExtractor
from src.models.signals import BaseSignal


class ACCFeatureExtractor(BaseFeatureExtractor):
    """Extract per-axis summaries and synchronized raw acceleration magnitude."""

    name = "acc"
    supported_signals = frozenset({"ACC"})
    _axis_names = ("X", "Y", "Z")

    def extract(
        self,
        signal: BaseSignal | FeatureInput,
        validity_mask: np.ndarray | None = None,
    ) -> FeatureResult:
        data = self._input(signal)
        if not self.supports(data.name):
            return FeatureResult(
                signal_name=data.name,
                extractor_name=self.name,
                status=FeatureStatus.SKIPPED,
                features={},
                stored_rows=data.stored_rows,
                valid_grid_rows=data.valid_grid_rows(validity_mask),
                candidate_observations=0,
                valid_observations=0,
                valid_data_percentage=None,
                parameters=self._parameters(),
                reason="unsupported_signal",
            )
        if data.values.ndim != 2 or data.values.shape[1] != 3:
            raise ValueError("ACC features require synchronized X, Y, and Z columns")
        values, valid, candidates = _observation_rows(data, validity_mask, self.config)
        observations = values if np.all(valid) else values[valid]
        count = len(observations)
        coverage = 100.0 * count / candidates if candidates else 0.0
        status, reason = _status(count, candidates, self.config)
        features: dict[str, float] = {}
        if status is FeatureStatus.EXTRACTED:
            for axis, column in zip(self._axis_names, observations.T):
                features.update({
                    f"{axis}_{name}": value
                    for name, value in self._calculate(column).items()
                })
            magnitude = np.sqrt(np.sum(np.square(observations), axis=1))
            features.update({
                f"magnitude_{name}": value
                for name, value in self._calculate(magnitude).items()
            })
        else:
            features = {
                f"{axis}_{name}": float("nan")
                for axis in (*self._axis_names, "magnitude")
                for name in self.config.statistics
            }
        return FeatureResult(
            signal_name=data.name,
            extractor_name=self.name,
            status=status,
            features=features,
            stored_rows=data.stored_rows,
            valid_grid_rows=data.valid_grid_rows(validity_mask),
            candidate_observations=candidates,
            valid_observations=count,
            valid_data_percentage=coverage,
            parameters=self._parameters(data),
            reason=reason,
        )

    def _calculate(self, values: np.ndarray) -> dict[str, float]:
        return StatisticalFeatureExtractor(self.config)._calculate(values)

    def _parameters(self, data: FeatureInput | None = None) -> dict[str, object]:
        return {
            "statistics": self.config.statistics,
            "ddof": self.config.ddof,
            "magnitude_definition": "sqrt(ACC_X^2 + ACC_Y^2 + ACC_Z^2)",
            "axes_synchronized_by": "shared ACC timestamps and row validity",
            "magnitude_interpretation": (
                "raw magnitude includes gravity; it is not dynamic activity"
            ),
            "resampling_policy": self.config.resampling_policy,
            "original_sampling_rate": (
                data.original_sampling_rate if data is not None else None
            ),
            "storage_sampling_rate": (
                data.storage_sampling_rate if data is not None else None
            ),
            "unit": data.unit if data is not None else None,
            "timestamp_start": (
                float(data.timestamps[0]) if data is not None and data.stored_rows else None
            ),
            "timestamp_end": (
                float(data.timestamps[-1]) if data is not None and data.stored_rows else None
            ),
            "continuous_segment_count": (
                sum(stop > start for start, stop in data.segment_ranges)
                if data is not None else None
            ),
        }


class IBIDescriptiveFeatureExtractor(BaseFeatureExtractor):
    """Optional stored-representation IBI summaries; not validated HRV."""

    name = "ibi_descriptive"
    supported_signals = frozenset({"IBI"})

    def extract(
        self,
        signal: BaseSignal | FeatureInput,
        validity_mask: np.ndarray | None = None,
    ) -> FeatureResult:
        data = self._input(signal)
        if not self.supports(data.name):
            return FeatureResult(
                signal_name=data.name,
                extractor_name=self.name,
                status=FeatureStatus.SKIPPED,
                features={},
                stored_rows=data.stored_rows,
                valid_grid_rows=data.valid_grid_rows(validity_mask),
                candidate_observations=0,
                valid_observations=0,
                valid_data_percentage=None,
                parameters={},
                reason="unsupported_signal",
            )
        if getattr(data, "representation", None) == "grid_aligned":
            return FeatureResult(
                signal_name=data.name,
                extractor_name=self.name,
                status=FeatureStatus.SKIPPED,
                features={},
                stored_rows=data.stored_rows,
                valid_grid_rows=data.valid_grid_rows(validity_mask),
                candidate_observations=0,
                valid_observations=0,
                valid_data_percentage=None,
                parameters={"representation": "grid_aligned"},
                reason="grid_aligned_ibi_is_not_a_validated_beat_sequence",
            )
        if data.values.ndim != 1:
            raise ValueError("IBI descriptive features require scalar samples")
        values, valid, candidates = _observation_rows(data, validity_mask, self.config)
        observations = values if np.all(valid) else values[valid]
        count = len(observations)
        coverage = 100.0 * count / candidates if candidates else 0.0
        status, reason = _status(count, candidates, self.config)
        statistic_features = (
            StatisticalFeatureExtractor(self.config)._calculate(observations)
            if status is FeatureStatus.EXTRACTED else
            {name: float("nan") for name in self.config.statistics}
        )
        return FeatureResult(
            signal_name=data.name,
            extractor_name=self.name,
            status=status,
            features={f"descriptive_{name}": value
                      for name, value in statistic_features.items()},
            stored_rows=data.stored_rows,
            valid_grid_rows=data.valid_grid_rows(validity_mask),
            candidate_observations=candidates,
            valid_observations=count,
            valid_data_percentage=coverage,
            parameters={
                "statistics": self.config.statistics,
                "meaning": "descriptive statistics of validated stored beat intervals",
                "resampling_policy": self.config.resampling_policy,
                "unit": data.unit,
                "timestamp_start": float(data.timestamps[0]) if data.stored_rows else None,
                "timestamp_end": float(data.timestamps[-1]) if data.stored_rows else None,
                "continuous_segment_count": sum(
                    stop > start for start, stop in data.segment_ranges
                ),
            },
            reason=reason,
        )


class IBIHRVFeatureExtractor(BaseFeatureExtractor):
    """Explicitly skipped HRV extractor; Phase D does not reconstruct or calculate HRV."""

    name = "hrv"
    supported_signals = frozenset({"IBI"})

    def extract(
        self,
        signal: BaseSignal | FeatureInput,
        validity_mask: np.ndarray | None = None,
    ) -> FeatureResult:
        data = self._input(signal)
        representation = data.representation or "unknown"
        reason = (
            "grid_aligned_ibi_is_not_a_validated_beat_sequence"
            if representation == "grid_aligned"
            else "hrv_calculation_is_out_of_scope_for_phase_d"
        )
        return FeatureResult(
            signal_name=data.name,
            extractor_name=self.name,
            status=FeatureStatus.SKIPPED,
            features={},
            stored_rows=data.stored_rows,
            valid_grid_rows=data.valid_grid_rows(validity_mask),
            candidate_observations=0,
            valid_observations=0,
            valid_data_percentage=None,
            parameters={
                "representation": representation,
                "implemented_hrv_features": (),
            },
            reason=reason,
        )
