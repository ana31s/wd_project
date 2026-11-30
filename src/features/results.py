"""Structured feature extraction results and tabular export helpers."""

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Iterable, Mapping

import pandas as pd


class FeatureStatus(str, Enum):
    EXTRACTED = "extracted"
    INSUFFICIENT_DATA = "insufficient_data"
    SKIPPED = "skipped"


@dataclass(frozen=True)
class FeatureResult:
    signal_name: str
    extractor_name: str
    status: FeatureStatus
    features: Mapping[str, float]
    stored_rows: int
    candidate_observations: int
    valid_observations: int
    valid_data_percentage: float | None
    parameters: Mapping[str, object] = field(default_factory=dict)
    reason: str | None = None
    valid_grid_rows: int = 0

    def __post_init__(self) -> None:
        if min(
            self.stored_rows, self.valid_grid_rows, self.candidate_observations,
            self.valid_observations,
        ) < 0:
            raise ValueError("Feature observation counts must be nonnegative")
        if self.valid_grid_rows > self.stored_rows:
            raise ValueError("Valid grid rows cannot exceed stored rows")
        if self.valid_observations > self.candidate_observations:
            raise ValueError("Valid observations cannot exceed candidate observations")
        if self.valid_data_percentage is not None and not (
            0 <= self.valid_data_percentage <= 100
        ):
            raise ValueError("valid_data_percentage must be between 0 and 100")
        object.__setattr__(self, "features", dict(self.features))
        object.__setattr__(self, "parameters", dict(self.parameters))


def feature_results_to_dataframe(
    results: Iterable[FeatureResult],
    *,
    metadata: Mapping[str, object] | None = None,
) -> pd.DataFrame:
    """Create one feature row per extractor result, without embedding signal arrays."""
    rows = []
    for result in results:
        rows.append({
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
            **dict(metadata or {}),
            **dict(result.features),
        })
    return pd.DataFrame(rows)


@dataclass(frozen=True)
class FeatureTables:
    """Segment-, window-, stage-, and patient-level feature tables."""

    window_features: pd.DataFrame
    stage_features: pd.DataFrame
    patient_features: pd.DataFrame
    settings: Mapping[str, object] = field(default_factory=dict)
    segment_features: pd.DataFrame = field(default_factory=pd.DataFrame)

    def __post_init__(self) -> None:
        object.__setattr__(self, "settings", dict(self.settings))

    def export_csv(
        self, directory: str | Path, *, overwrite: bool = False
    ) -> dict[str, Path]:
        """Export all feature tables, refusing to overwrite existing files by default."""
        target = Path(directory)
        paths = {
            "segment_features": target / "segment_features.csv",
            "window_features": target / "window_features.csv",
            "stage_features": target / "stage_features.csv",
            "patient_features": target / "patient_features.csv",
        }
        existing = [path for path in paths.values() if path.exists()]
        if existing and not overwrite:
            raise FileExistsError(f"Feature output already exists: {existing[0]}")
        target.mkdir(parents=True, exist_ok=True)
        for name, path in paths.items():
            getattr(self, name).to_csv(path, index=False)
        return paths
