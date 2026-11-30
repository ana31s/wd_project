"""Shared plotting utilities for DREAMT visualization modules."""

from collections.abc import Iterable

import numpy as np


PSG_COLORS = {
    "W": "#8c8c8c",
    "N1": "#90c9df",
    "N2": "#4d91c6",
    "N3": "#214478",
    "R": "#f2a65a",
    "P": "#bfbfbf",
    "Missing": "#ededed",
}


def stage_group(stage: object) -> str:
    """Map an original PSG label to its coarse stage group."""
    if stage == "R":
        return "REM"
    if stage in {"N1", "N2", "N3"}:
        return "NREM"
    if stage == "W":
        return "Wake"
    return str(stage)


def validate_stages(stages: Iterable[str] | None) -> tuple[str, ...]:
    supported = {"W", "N1", "N2", "N3", "R", "P", "Missing"}
    if stages is None:
        return ("W", "N1", "N2", "N3", "R")
    result = tuple(dict.fromkeys(str(stage) for stage in stages))
    unknown = set(result).difference(supported)
    if unknown:
        raise ValueError(f"Unsupported PSG stage(s): {sorted(unknown)}")
    if any(stage in {"P", "Missing"} for stage in result) and len(result) == 0:
        raise ValueError("No stages selected")
    return result


def visualization_downsample(
    timestamps: np.ndarray,
    values: np.ndarray,
    max_samples: int = 100_000,
) -> tuple[np.ndarray, np.ndarray]:
    """Subsample arrays only for display; never use the result for calculations."""
    timestamps = np.asarray(timestamps)
    values = np.asarray(values)
    if max_samples < 2:
        raise ValueError("max_samples must be at least 2")
    count = len(timestamps)
    if count <= max_samples:
        return timestamps, values
    indices = np.linspace(0, count - 1, max_samples, dtype=int)
    indices = np.unique(indices)
    return timestamps[indices], values[indices]
