"""Configurable distributional statistics for scalar wearable signals."""

import numpy as np

from src.features.base import (
    BaseFeatureExtractor, FeatureInput, _observation_rows, _status,
)
from src.features.results import FeatureResult, FeatureStatus
from src.models.signals import BaseSignal


class StatisticalFeatureExtractor(BaseFeatureExtractor):
    """Calculate distributional features on valid independent observations.

    ``std`` and ``variance`` use the configured ``ddof`` and require at least
    two valid observations. They are NaN for smaller samples.
    """

    name = "statistical"
    supported_signals = frozenset({"BVP", "HR", "EDA", "TEMP"})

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
        if data.values.ndim != 1:
            raise ValueError(f"{data.name} statistical features require scalar samples")
        values, valid, candidates = _observation_rows(data, validity_mask, self.config)
        observations = values if np.all(valid) else values[valid]
        count = len(observations)
        coverage = 100.0 * count / candidates if candidates else 0.0
        status, reason = _status(count, candidates, self.config)
        features = (
            self._calculate(observations)
            if status is FeatureStatus.EXTRACTED
            else {name: float("nan") for name in self.config.statistics}
        )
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
        result: dict[str, float] = {}
        for name in self.config.statistics:
            if name == "mean":
                value = np.mean(values)
            elif name == "median":
                value = np.median(values)
            elif name == "std":
                value = (
                    np.std(values, ddof=self.config.ddof)
                    if len(values) > max(1, self.config.ddof) else np.nan
                )
            elif name == "variance":
                value = (
                    np.var(values, ddof=self.config.ddof)
                    if len(values) > max(1, self.config.ddof) else np.nan
                )
            elif name == "min":
                value = np.min(values)
            elif name == "max":
                value = np.max(values)
            elif name == "q05":
                value = np.percentile(values, 5)
            elif name == "q25":
                value = np.percentile(values, 25)
            elif name == "q75":
                value = np.percentile(values, 75)
            elif name == "q95":
                value = np.percentile(values, 95)
            elif name == "iqr":
                value = np.percentile(values, 75) - np.percentile(values, 25)
            else:
                value = np.max(values) - np.min(values)
            result[name] = float(value)
        return result

    def _parameters(self, data: FeatureInput | None = None) -> dict[str, object]:
        return {
            "statistics": self.config.statistics,
            "ddof": self.config.ddof,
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
            "minimum_valid_observations": self.config.minimum_valid_observations,
            "minimum_valid_coverage": self.config.minimum_valid_coverage,
        }
