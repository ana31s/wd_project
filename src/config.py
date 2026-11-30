"""Configuration for DREAMT data access and annotation queries."""

from dataclasses import dataclass, field
from math import isfinite
from numbers import Real
from pathlib import Path
from string import Formatter
from typing import Literal, Mapping

STORAGE_SAMPLING_RATE = 64.0
STAGES = frozenset({"P", "W", "N1", "N2", "N3", "R", "Missing"})
REM = frozenset({"R"})
NREM = frozenset({"N1", "N2", "N3"})
ELIGIBLE_STAGES = frozenset({"W", "R", "N1", "N2", "N3"})


@dataclass(frozen=True)
class DataConfig:
    dataset_dir: Path = Path("data")
    participant_info_path: Path | None = None
    recording_dir: Path | None = None
    recording_suffix: str = "_whole_df.csv"
    chunk_size: int = 100_000
    storage_sampling_rate: float = STORAGE_SAMPLING_RATE
    epoch_origins: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if not isfinite(self.storage_sampling_rate) or self.storage_sampling_rate <= 0:
            raise ValueError("storage_sampling_rate must be finite and positive")
        if not self.recording_suffix or not self.recording_suffix.endswith(".csv"):
            raise ValueError("recording_suffix must end in .csv")
        if Path(self.recording_suffix).name != self.recording_suffix:
            raise ValueError("recording_suffix must not contain a path")
        if not isinstance(self.epoch_origins, Mapping):
            raise ValueError("epoch_origins must be a mapping of participant IDs to finite numbers")
        validated_origins = {}
        for participant_id, origin in self.epoch_origins.items():
            if (
                not isinstance(participant_id, str)
                or not participant_id
                or participant_id.strip() != participant_id
                or participant_id in {".", ".."}
                or "/" in participant_id
                or "\\" in participant_id
            ):
                raise ValueError(f"Invalid participant ID in epoch_origins: {participant_id!r}")
            if isinstance(origin, bool) or not isinstance(origin, Real) or not isfinite(origin):
                raise ValueError(
                    f"Epoch origin for participant {participant_id!r} must be a finite number"
                )
            validated_origins[participant_id] = float(origin)
        object.__setattr__(self, "epoch_origins", validated_origins)


@dataclass(frozen=True)
class AHIClassificationConfig:
    moderate_threshold: float = 5
    high_threshold: float = 15

    def __post_init__(self) -> None:
        if not 0 <= self.moderate_threshold < self.high_threshold < float("inf"):
            raise ValueError("AHI thresholds must be finite, nonnegative and increasing")


@dataclass(frozen=True)
class PSGConfig:
    excluded_stages: frozenset[str] = frozenset({"P", "Missing"})
    unknown_stage_policy: Literal["reject_for_stage_analysis", "allow"] = "reject_for_stage_analysis"
    transition_policy: Literal["reject", "majority_stage", "allow_mixed"] = "reject"
    epoch_duration_seconds: float = 30.0
    epoch_origin_seconds: float | None = None
    stage_groups: Mapping[str, frozenset[str]] = field(
        default_factory=lambda: {"REM": REM, "NREM": NREM}
    )

    def __post_init__(self) -> None:
        if not self.excluded_stages <= STAGES:
            raise ValueError("Unknown excluded PSG stage")
        if self.unknown_stage_policy not in {"reject_for_stage_analysis", "allow"}:
            raise ValueError("Unknown PSG unknown-stage policy")
        if self.transition_policy not in {"reject", "majority_stage", "allow_mixed"}:
            raise ValueError("Unknown PSG transition policy")
        if not isfinite(self.epoch_duration_seconds) or self.epoch_duration_seconds <= 0:
            raise ValueError("epoch_duration_seconds must be finite and positive")
        if self.epoch_origin_seconds is not None and (
            isinstance(self.epoch_origin_seconds, bool)
            or not isinstance(self.epoch_origin_seconds, Real)
            or not isfinite(self.epoch_origin_seconds)
        ):
            raise ValueError("epoch_origin_seconds must be a finite number")
        for name, stages in self.stage_groups.items():
            if name in STAGES or not stages or not stages <= STAGES - {"Missing"}:
                raise ValueError(f"Invalid PSG stage group: {name}")


@dataclass(frozen=True)
class QualityConfig:
    """Signal QC selection, exclusion policy, and per-check signal settings."""

    enabled_checks: frozenset[str] = frozenset({
        "missing_values", "timestamp_integrity",
    })
    exclusionary_checks: frozenset[str] = frozenset({
        "missing_values", "timestamp_integrity",
    })
    check_parameters: Mapping[str, Mapping[str, Mapping[str, object]]] = field(
        default_factory=dict
    )
    exclusionary_checks_by_signal: Mapping[str, frozenset[str]] = field(
        default_factory=dict
    )

    def __post_init__(self) -> None:
        for field_name in ("enabled_checks", "exclusionary_checks"):
            values = getattr(self, field_name)
            if not isinstance(values, (set, frozenset)) or any(
                not isinstance(name, str) or not name for name in values
            ):
                raise ValueError(f"{field_name} must contain nonempty check names")
        if not isinstance(self.check_parameters, Mapping):
            raise ValueError("check_parameters must map check names to signal settings")
        for check_name, signals in self.check_parameters.items():
            if not isinstance(check_name, str) or not check_name or not isinstance(signals, Mapping):
                raise ValueError("check_parameters must map check names to signal settings")
            for signal_name, parameters in signals.items():
                if (
                    not isinstance(signal_name, str)
                    or not signal_name
                    or not isinstance(parameters, Mapping)
                ):
                    raise ValueError(
                        f"Settings for check {check_name!r} must map signal names to parameters"
                    )
        if not isinstance(self.exclusionary_checks_by_signal, Mapping):
            raise ValueError("exclusionary_checks_by_signal must map signals to check names")
        for signal_name, checks in self.exclusionary_checks_by_signal.items():
            if (
                not isinstance(signal_name, str)
                or not signal_name
                or not isinstance(checks, (set, frozenset))
                or any(not isinstance(name, str) or not name for name in checks)
            ):
                raise ValueError(
                    "exclusionary_checks_by_signal must map signal names to sets of check names"
                )

    def parameters_for(self, check_name: str, signal_name: str) -> dict[str, object]:
        """Return wildcard defaults overridden by settings for one signal."""
        check_settings = self.check_parameters.get(check_name, {})
        return {
            **check_settings.get("*", {}),
            **check_settings.get(signal_name, {}),
        }

    def enabled_checks_for(self, signal_name: str) -> frozenset[str]:
        """Return globally enabled checks plus checks configured for this signal."""
        enabled = set(self.enabled_checks)
        enabled.update(self.exclusionary_checks_by_signal.get("*", ()))
        enabled.update(self.exclusionary_checks_by_signal.get(signal_name, ()))
        enabled.update(
            check_name
            for check_name, signal_settings in self.check_parameters.items()
            if "*" in signal_settings or signal_name in signal_settings
        )
        return frozenset(enabled)

    def exclusionary_checks_for(self, signal_name: str) -> frozenset[str]:
        """Return global exclusions plus exclusions selected for this signal."""
        return frozenset(
            self.exclusionary_checks
            | self.exclusionary_checks_by_signal.get("*", frozenset())
            | self.exclusionary_checks_by_signal.get(signal_name, frozenset())
        )


@dataclass(frozen=True)
class PreprocessingConfig:
    """Non-destructive selections to apply before later analysis."""

    enabled_operations: frozenset[str] = frozenset({
        "qc_mask", "interval_selection", "stage_selection",
    })
    exclusionary_checks: frozenset[str] | None = None
    selected_stages: frozenset[str] | None = None
    start_seconds: float | None = None
    end_seconds: float | None = None

    def __post_init__(self) -> None:
        operations = frozenset(self.enabled_operations)
        allowed = {"qc_mask", "interval_selection", "stage_selection"}
        if not operations <= allowed:
            raise ValueError(f"Unknown preprocessing operation(s): {sorted(operations - allowed)}")
        object.__setattr__(self, "enabled_operations", operations)
        if self.exclusionary_checks is not None:
            object.__setattr__(self, "exclusionary_checks", frozenset(self.exclusionary_checks))
        if self.selected_stages is not None:
            stages = frozenset(self.selected_stages)
            if not stages <= STAGES:
                raise ValueError("selected_stages contains an unknown PSG stage")
            object.__setattr__(self, "selected_stages", stages)
        for field_name in ("start_seconds", "end_seconds"):
            value = getattr(self, field_name)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value)
            ):
                raise ValueError(f"{field_name} must be a finite number")
        if (
            self.start_seconds is not None
            and self.end_seconds is not None
            and self.start_seconds >= self.end_seconds
        ):
            raise ValueError("start_seconds must be less than end_seconds")


@dataclass(frozen=True)
class WindowConfig:
    """Time-based analysis-window and stage-assignment policies."""

    duration_seconds: float
    step_seconds: float | None = None
    overlap_seconds: float | None = None
    start_seconds: float | None = None
    end_seconds: float | None = None
    minimum_valid_coverage: float | None = None
    stage_assignment_policy: Literal["single_stage", "majority_stage", "mixed_stage"] = (
        "single_stage"
    )
    allowed_stages: frozenset[str] | None = None
    minimum_majority_coverage: float = 0.5
    incomplete_policy: Literal["reject", "include"] = "reject"
    boundary_tolerance_seconds: float = 1e-9

    def __post_init__(self) -> None:
        def finite_number(name: str, value: float, *, positive: bool = False) -> float:
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not isfinite(value)
                or (positive and value <= 0)
            ):
                qualifier = "positive and finite" if positive else "finite"
                raise ValueError(f"{name} must be {qualifier}")
            return float(value)

        duration = finite_number("duration_seconds", self.duration_seconds, positive=True)
        object.__setattr__(self, "duration_seconds", duration)
        if self.step_seconds is not None and self.overlap_seconds is not None:
            raise ValueError("Specify step_seconds or overlap_seconds, not both")
        if self.step_seconds is not None:
            step = finite_number("step_seconds", self.step_seconds, positive=True)
        elif self.overlap_seconds is not None:
            overlap = finite_number("overlap_seconds", self.overlap_seconds)
            if overlap < 0 or overlap >= duration:
                raise ValueError("overlap_seconds must be in [0, duration_seconds)")
            step = duration - overlap
        else:
            step = duration
        object.__setattr__(self, "step_seconds", step)
        if self.start_seconds is not None:
            finite_number("start_seconds", self.start_seconds)
        if self.end_seconds is not None:
            finite_number("end_seconds", self.end_seconds)
        if (
            self.start_seconds is not None
            and self.end_seconds is not None
            and self.start_seconds >= self.end_seconds
        ):
            raise ValueError("start_seconds must be less than end_seconds")
        if self.minimum_valid_coverage is not None:
            coverage = finite_number("minimum_valid_coverage", self.minimum_valid_coverage)
            if not 0 <= coverage <= 1:
                raise ValueError("minimum_valid_coverage must be between 0 and 1")
        if self.stage_assignment_policy not in {
            "single_stage", "majority_stage", "mixed_stage",
        }:
            raise ValueError("Unknown stage_assignment_policy")
        if self.allowed_stages is not None:
            stages = frozenset(self.allowed_stages)
            if not stages <= STAGES:
                raise ValueError("allowed_stages contains an unknown PSG stage")
            object.__setattr__(self, "allowed_stages", stages)
        majority = finite_number(
            "minimum_majority_coverage", self.minimum_majority_coverage
        )
        if not 0 < majority <= 1:
            raise ValueError("minimum_majority_coverage must be in (0, 1]")
        object.__setattr__(self, "minimum_majority_coverage", majority)
        if self.incomplete_policy not in {"reject", "include"}:
            raise ValueError("incomplete_policy must be 'reject' or 'include'")
        tolerance = finite_number(
            "boundary_tolerance_seconds", self.boundary_tolerance_seconds
        )
        if tolerance < 0:
            raise ValueError("boundary_tolerance_seconds must be nonnegative")


@dataclass(frozen=True)
class FeatureConfig:
    """Conservative feature selection, sampling, and aggregation settings."""

    enabled_signals: frozenset[str] = frozenset({"BVP", "HR", "EDA", "TEMP", "ACC"})
    enabled_extractors: frozenset[str] = frozenset({"statistical", "acc"})
    statistics: tuple[str, ...] = (
        "mean", "median", "std", "variance", "min", "max", "q25", "q75", "iqr",
    )
    ddof: int = 0
    resampling_policy: Literal["independent_observations", "stored_grid"] = (
        "independent_observations"
    )
    minimum_valid_observations: int = 1
    minimum_valid_coverage: float | None = None
    include_rejected_windows: bool = False
    output_levels: frozenset[str] = frozenset({"window", "segment", "stage", "patient"})
    stage_groups: Mapping[str, frozenset[str]] = field(
        default_factory=lambda: {
            "REM": REM,
            "NREM": NREM,
            "sleep": NREM | REM,
            "eligible": ELIGIBLE_STAGES,
        }
    )
    feature_name_template: str = "{signal}_{feature}_{stage}"

    def __post_init__(self) -> None:
        if not isinstance(self.enabled_signals, (set, frozenset)) or any(
            not isinstance(name, str) or not name for name in self.enabled_signals
        ):
            raise ValueError("enabled_signals must contain nonempty signal names")
        signals = frozenset(name.upper() for name in self.enabled_signals)
        supported_signals = {"BVP", "HR", "EDA", "TEMP", "ACC", "IBI"}
        if not signals <= supported_signals:
            raise ValueError(f"Unknown enabled signal(s): {sorted(signals - supported_signals)}")
        object.__setattr__(self, "enabled_signals", signals)

        if not isinstance(self.enabled_extractors, (set, frozenset)) or any(
            not isinstance(name, str) or not name for name in self.enabled_extractors
        ):
            raise ValueError("enabled_extractors must contain nonempty extractor names")
        extractors = frozenset(self.enabled_extractors)
        supported_extractors = {"statistical", "acc", "ibi_descriptive", "hrv"}
        if not extractors <= supported_extractors:
            raise ValueError(
                f"Unknown feature extractor(s): {sorted(extractors - supported_extractors)}"
            )
        object.__setattr__(self, "enabled_extractors", extractors)

        if isinstance(self.statistics, str):
            raise ValueError("statistics must be a sequence of feature names")
        statistics = tuple(self.statistics)
        if any(not isinstance(name, str) or not name for name in statistics):
            raise ValueError("statistics must contain nonempty feature names")
        available_statistics = {
            "mean", "median", "std", "variance", "min", "max", "q05", "q25", "q75",
            "q95", "iqr", "range",
        }
        if not statistics or len(set(statistics)) != len(statistics) or not set(
            statistics
        ) <= available_statistics:
            raise ValueError("statistics must be unique supported statistical feature names")
        object.__setattr__(self, "statistics", statistics)
        if isinstance(self.ddof, bool) or not isinstance(self.ddof, int) or self.ddof < 0:
            raise ValueError("ddof must be a nonnegative integer")
        if self.resampling_policy not in {"independent_observations", "stored_grid"}:
            raise ValueError("Unknown resampling_policy")
        if (
            isinstance(self.minimum_valid_observations, bool)
            or not isinstance(self.minimum_valid_observations, int)
            or self.minimum_valid_observations < 1
        ):
            raise ValueError("minimum_valid_observations must be a positive integer")
        if self.minimum_valid_coverage is not None and (
            isinstance(self.minimum_valid_coverage, bool)
            or not isinstance(self.minimum_valid_coverage, Real)
            or not isfinite(self.minimum_valid_coverage)
            or not 0 <= self.minimum_valid_coverage <= 1
        ):
            raise ValueError("minimum_valid_coverage must be between 0 and 1")
        if not isinstance(self.include_rejected_windows, bool):
            raise ValueError("include_rejected_windows must be a boolean")
        levels = frozenset(self.output_levels)
        supported_levels = {"window", "segment", "stage", "patient"}
        if not levels <= supported_levels:
            raise ValueError(f"Unknown feature output level(s): {sorted(levels - supported_levels)}")
        object.__setattr__(self, "output_levels", levels)
        if not isinstance(self.stage_groups, Mapping):
            raise ValueError("stage_groups must map group names to PSG stages")
        groups: dict[str, frozenset[str]] = {}
        supported_stages = ELIGIBLE_STAGES
        for name, stages in self.stage_groups.items():
            if not isinstance(name, str) or not name or name in supported_stages:
                raise ValueError(f"Invalid feature stage-group name: {name!r}")
            if isinstance(stages, (str, bytes)):
                raise ValueError(f"Invalid PSG stages for feature group {name!r}")
            try:
                stage_set = frozenset(stages)
            except TypeError as exc:
                raise ValueError(f"Invalid PSG stages for feature group {name!r}") from exc
            if not stage_set or not stage_set <= supported_stages:
                raise ValueError(f"Invalid PSG stages for feature group {name!r}")
            groups[name] = stage_set
        object.__setattr__(self, "stage_groups", groups)
        if not isinstance(self.feature_name_template, str) or not self.feature_name_template:
            raise ValueError("feature_name_template must be a nonempty format string")
        try:
            fields = {
                field_name for _, field_name, _, _ in Formatter().parse(
                    self.feature_name_template
                ) if field_name
            }
        except ValueError as exc:
            raise ValueError("feature_name_template is not a valid format string") from exc
        if not {"signal", "feature", "stage"} <= fields or fields - {
            "signal", "feature", "stage",
        }:
            raise ValueError(
                "feature_name_template must include {signal}, {feature}, and {stage}"
            )
