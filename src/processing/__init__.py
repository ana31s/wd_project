"""Non-destructive preprocessing and time-based window generation."""

from src.processing.preprocessing import ProcessedSignal, SignalPreprocessor
from src.processing.windows import (
    AnalysisWindow, SignalWindow, WindowDataSegment, WindowGenerator, windows_to_dataframe,
)

__all__ = [
    "AnalysisWindow",
    "ProcessedSignal",
    "SignalPreprocessor",
    "SignalWindow",
    "WindowDataSegment",
    "WindowGenerator",
    "windows_to_dataframe",
]
