"""Reusable QC calibration, retention, cohort, and export helpers."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import ELIGIBLE_STAGES, QualityConfig, WindowConfig
from src.io.patient_repository import PatientRepository
from src.models.patient_info import PatientInfo, extract_hypertension_status
from src.models.psg_labels import PSGLabels
from src.models.recording import NightRecording
from src.models.signals import BaseSignal
from src.processing.preprocessing import PreprocessingConfig, SignalPreprocessor
from src.processing.windows import AnalysisWindow, WindowGenerator
from src.quality.controller import QualityController
from src.quality.results import QCStatus, QualityReport

WINDOW_COLUMNS = (
    "config_id", "patient_id", "window_id", "start_s", "end_s", "duration_s",
    "stage", "stage_group", "stage_composition", "stage_eligible",
    "unannotated_stage_coverage", "signal", "signal_valid", "signal_accepted",
    "signal_rejected", "combined_rejected", "observed_samples", "valid_samples",
    "valid_coverage", "grid_coverage", "incomplete", "incomplete_reason",
    "rejection_reasons", "qc_flag_counts", "qc_interval_counts", "ahi",
    "ahi_binary", "ahi_three_category",
    "hypertension_status",
)


def _json_default(value: object) -> object:
    if isinstance(value, (set, frozenset, tuple)):
        return sorted(value) if isinstance(value, (set, frozenset)) else list(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if is_dataclass(value):
        return asdict(value)
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def canonical_json(value: object) -> str:
    """Return stable JSON for reproducibility identifiers and manifests."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=_json_default)


def configuration_id(configuration: object) -> str:
    """Return a short deterministic identifier for a JSON-serializable config."""
    digest = hashlib.sha256(canonical_json(configuration).encode("utf-8")).hexdigest()
    return digest[:12]


def ahi_group_labels(
    ahi: float | None,
    *,
    binary_threshold: float = 15.0,
    lower_threshold: float = 5.0,
    upper_threshold: float = 15.0,
) -> tuple[str | None, str | None]:
    """Classify continuous AHI using configurable, left-closed thresholds."""
    thresholds = (binary_threshold, lower_threshold, upper_threshold)
    if any(not np.isfinite(value) for value in thresholds):
        raise ValueError("AHI thresholds must be finite")
    if binary_threshold < 0 or lower_threshold < 0 or lower_threshold >= upper_threshold:
        raise ValueError("AHI thresholds must be nonnegative and increasing")
    if ahi is None or pd.isna(ahi):
        return None, None
    value = float(ahi)
    if not np.isfinite(value) or value < 0:
        raise ValueError("AHI must be finite and nonnegative")
    binary = f"<{binary_threshold:g}" if value < binary_threshold else f">={binary_threshold:g}"
    if value < lower_threshold:
        three = f"<{lower_threshold:g}"
    elif value < upper_threshold:
        three = f"{lower_threshold:g}-<{upper_threshold:g}"
    else:
        three = f">={upper_threshold:g}"
    return binary, three


def select_calibration_subset(
    participant_info: Mapping[str, PatientInfo],
    available_ids: Iterable[str],
    *,
    size: int = 12,
    seed: int = 2026,
    binary_threshold: float = 15.0,
    lower_threshold: float = 5.0,
    upper_threshold: float = 15.0,
) -> tuple[str, ...]:
    """Reproducibly sample across available AHI and hypertension metadata strata."""
    if size < 1:
        raise ValueError("size must be positive")
    ids = sorted(set(available_ids).intersection(participant_info))
    if not ids:
        return ()
    rng = np.random.default_rng(seed)
    strata: dict[tuple[str, str], list[str]] = {}
    for patient_id in ids:
        info = participant_info[patient_id]
        _, ahi_group = ahi_group_labels(
            info.ahi,
            binary_threshold=binary_threshold,
            lower_threshold=lower_threshold,
            upper_threshold=upper_threshold,
        )
        key = (
            ahi_group or "AHI_missing",
            extract_hypertension_status(info.medical_history),
        )
        strata.setdefault(key, []).append(patient_id)
    for values in strata.values():
        rng.shuffle(values)

    selected: list[str] = []
    while len(selected) < min(size, len(ids)):
        added = False
        for key in sorted(strata):
            if strata[key]:
                selected.append(strata[key].pop())
                added = True
                if len(selected) == min(size, len(ids)):
                    break
        if not added:
            break
    return tuple(selected)


def _stage_group(stage: str | None) -> str:
    if stage == "W":
        return "W"
    if stage == "R":
        return "REM"
    if stage in {"N1", "N2", "N3"}:
        return "NREM"
    if stage == "Mixed":
        return "Mixed"
    return "Unknown"


def _window_flag_counts(
    signal: BaseSignal,
    report: QualityReport,
    start: float,
    end: float,
) -> tuple[dict[str, int | None], dict[str, int | None]]:
    left = int(np.searchsorted(signal.timestamps, start, side="left"))
    right = int(np.searchsorted(signal.timestamps, end, side="left"))
    counts: dict[str, int | None] = {}
    interval_counts: dict[str, int | None] = {}
    for result in report.results:
        if result.status is QCStatus.SKIPPED or result.flagged_mask is None:
            counts[result.check_name] = None
        else:
            counts[result.check_name] = int(
                np.count_nonzero(result.flagged_mask[left:right])
            )
        if result.status is QCStatus.SKIPPED:
            interval_counts[result.check_name] = None
        else:
            interval_counts[result.check_name] = sum(
                item.start is not None
                and item.start < end
                and (item.end is None or item.end > start)
                for item in result.flagged_intervals
            )
    return counts, interval_counts


def saved_policy_sample_mask(
    signal: BaseSignal, report: QualityReport, quality_config: QualityConfig,
    active_rejection_checks: Iterable[str], patient_id: str,
) -> np.ndarray:
    """Apply the finalized baseline and per-signal checks to source rows."""
    base_valid = report.combined_validity_mask()
    if base_valid is None:
        raise ValueError(
            f"{patient_id}/{signal.name}: baseline exclusionary QC checks are incomplete"
        )
    validity = base_valid.copy()
    result_by_name = {result.check_name: result for result in report.results}
    for check_name in set(active_rejection_checks):
        if check_name in quality_config.exclusionary_checks:
            continue
        result = result_by_name.get(check_name)
        if result is None or result.status is QCStatus.SKIPPED or result.flagged_mask is None:
            reason = result.reason if result is not None else "check is not configured"
            raise ValueError(
                f"{patient_id}/{signal.name}: cannot apply QC check {check_name!r}: {reason}"
            )
        validity &= ~result.flagged_mask

    return validity


def evaluate_signal_windows(
    signal: BaseSignal,
    *,
    patient_id: str,
    labels: PSGLabels,
    quality_config: QualityConfig,
    window_config: WindowConfig,
    config_id: str,
    active_rejection_checks: Iterable[str] = (),
    included_stages: Iterable[str] = ELIGIBLE_STAGES,
    ahi: float | None = None,
    medical_history: str | None = None,
    binary_ahi_threshold: float = 15.0,
    ahi_lower_threshold: float = 5.0,
    ahi_upper_threshold: float = 15.0,
) -> tuple[pd.DataFrame, QualityReport, tuple[AnalysisWindow, ...]]:
    """Run existing QC and window APIs for one signal; never changes source arrays."""
    stages = frozenset(included_stages)
    if not stages or not stages <= ELIGIBLE_STAGES:
        raise ValueError("included_stages must be a nonempty subset of eligible DREAMT stages")
    if window_config.allowed_stages != stages:
        raise ValueError("WindowConfig.allowed_stages must match included_stages explicitly")
    if window_config.incomplete_policy != "reject":
        raise ValueError("QC calibration must reject incomplete windows and recording gaps")
    report = QualityController(config=quality_config).run(signal)
    if signal.n_samples == 0:
        return pd.DataFrame(columns=WINDOW_COLUMNS), report, ()
    validity = saved_policy_sample_mask(
        signal, report, quality_config, active_rejection_checks, patient_id
    )

    preprocessor = SignalPreprocessor(
        PreprocessingConfig(enabled_operations=frozenset({"qc_mask"}))
    )
    processed = preprocessor.process(
        signal, qc_mask=validity, psg_labels=labels
    )
    windows = WindowGenerator(window_config).generate(
        processed, psg_labels=labels, patient_id=patient_id,
        recording_id=signal.signal_id,
    )
    ahi_binary, ahi_three = ahi_group_labels(
        ahi,
        binary_threshold=binary_ahi_threshold,
        lower_threshold=ahi_lower_threshold,
        upper_threshold=ahi_upper_threshold,
    )
    hypertension = extract_hypertension_status(medical_history)
    rows = []
    for index, window in enumerate(windows):
        composition = dict(window.stage_coverage)
        stage_eligible = (
            window.stage_status == "assigned"
            and bool(composition)
            and set(composition) <= stages
            and all(float(fraction) > 0 for fraction in composition.values())
            and (window.unannotated_stage_coverage or 0.0) <= 1e-12
        )
        signal_window = window.signals[signal.name]
        flags, interval_flags = _window_flag_counts(
            signal, report, window.start, window.end
        )
        reasons = []
        if window.stage_rejection_reason:
            reasons.append(window.stage_rejection_reason)
        if signal_window.rejection_reason:
            reasons.append(signal_window.rejection_reason)
        failed_checks = [
            check_name for check_name, count in flags.items()
            if (count is not None and count > 0)
            or (interval_flags.get(check_name) is not None
                and interval_flags[check_name] > 0)
        ]
        if not signal_window.accepted:
            reasons.extend(f"qc:{name}" for name in failed_checks)
        rows.append({
            "config_id": config_id,
            "patient_id": patient_id,
            "window_id": index,
            "start_s": float(window.start),
            "end_s": float(window.end),
            "duration_s": float(window.duration_seconds),
            "stage": window.stage or "Unknown",
            "stage_group": _stage_group(window.stage),
            "stage_composition": canonical_json(composition),
            "stage_eligible": bool(stage_eligible),
            "unannotated_stage_coverage": window.unannotated_stage_coverage,
            "signal": signal.name,
            "signal_valid": bool(signal_window.valid_sample_count > 0),
            "signal_accepted": bool(stage_eligible and signal_window.accepted),
            "signal_rejected": bool(stage_eligible and not signal_window.accepted),
            "combined_rejected": False,
            "observed_samples": signal_window.observed_sample_count,
            "valid_samples": signal_window.valid_sample_count,
            "valid_coverage": signal_window.valid_sample_percentage / 100.0,
            "grid_coverage": signal_window.grid_row_coverage_percentage / 100.0,
            "incomplete": signal_window.incomplete,
            "incomplete_reason": signal_window.incomplete_reason,
            "rejection_reasons": canonical_json(list(dict.fromkeys(reasons))),
            "qc_flag_counts": canonical_json(flags),
            "qc_interval_counts": canonical_json(interval_flags),
            "ahi": ahi,
            "ahi_binary": ahi_binary,
            "ahi_three_category": ahi_three,
            "hypertension_status": hypertension,
            **{
                f"qc_flag_{name}": (
                    None if count is None and interval_flags.get(name) is None
                    else (count or 0) > 0 or (interval_flags.get(name) or 0) > 0
                )
                for name, count in flags.items()
            },
        })

    frame = pd.DataFrame(rows)
    for column in WINDOW_COLUMNS:
        if column not in frame:
            frame[column] = pd.Series(dtype="object")
    if not frame.empty:
        frame.loc[:, "combined_rejected"] = (
            frame["stage_eligible"] & frame["signal_rejected"]
        )
    return frame, report, windows


def evaluate_recording(
    recording: NightRecording,
    *,
    patient_id: str,
    signal_names: Iterable[str],
    quality_config: QualityConfig,
    window_config: WindowConfig,
    config_id: str,
    active_rejection_checks: Iterable[str] | Mapping[str, Iterable[str]] = (),
    included_stages: Iterable[str] = ELIGIBLE_STAGES,
    ahi: float | None = None,
    medical_history: str | None = None,
    binary_ahi_threshold: float = 15.0,
    ahi_lower_threshold: float = 5.0,
    ahi_upper_threshold: float = 15.0,
) -> pd.DataFrame:
    """Process one participant sequentially by signal to bound working memory."""
    labels = recording.psg_labels
    frames = []
    for name in dict.fromkeys(str(item).upper() for item in signal_names):
        signal = recording.get_signal(name)
        if isinstance(active_rejection_checks, Mapping):
            active_checks = set(active_rejection_checks.get("*", ()))
            active_checks.update(active_rejection_checks.get(name, ()))
        else:
            active_checks = set(active_rejection_checks)
        frame, _, _ = evaluate_signal_windows(
            signal,
            patient_id=patient_id,
            labels=labels,
            quality_config=quality_config,
            window_config=window_config,
            config_id=config_id,
            active_rejection_checks=active_checks,
            included_stages=included_stages,
            ahi=ahi,
            medical_history=medical_history,
            binary_ahi_threshold=binary_ahi_threshold,
            ahi_lower_threshold=ahi_lower_threshold,
            ahi_upper_threshold=ahi_upper_threshold,
        )
        frames.append(frame)
        del signal
    if not frames:
        return pd.DataFrame(columns=WINDOW_COLUMNS)
    combined = pd.concat(frames, ignore_index=True)
    return combine_signal_rejections(combined)


def combine_signal_rejections(windows: pd.DataFrame) -> pd.DataFrame:
    """Set combined rejection only when every signal rejects an eligible window."""
    result = windows.copy()
    if result.empty:
        return result
    result["combined_rejected"] = False
    group_columns = ["config_id", "patient_id", "window_id", "start_s", "end_s"]
    for _, indices in result.groupby(group_columns, dropna=False).groups.items():
        rows = result.loc[indices]
        if rows["stage_eligible"].all():
            result.loc[indices, "combined_rejected"] = bool(
                rows["signal_rejected"].all()
            )
    return result


def participant_retention_summary(windows: pd.DataFrame) -> pd.DataFrame:
    """Summarize eligible and rejected windows independently by participant/signal."""
    columns = [
        "config_id", "patient_id", "signal", "eligible_windows", "rejected_windows",
        "rejected_percentage", "rejection_reasons", "ahi", "ahi_binary",
        "ahi_three_category", "hypertension_status",
    ]
    if windows.empty:
        return pd.DataFrame(columns=columns)
    keys = ["config_id", "patient_id", "signal"]
    participant_metadata = windows.groupby(
        keys, dropna=False, sort=True
    ).agg(
        ahi=("ahi", "first"),
        ahi_binary=("ahi_binary", "first"),
        ahi_three_category=("ahi_three_category", "first"),
        hypertension_status=("hypertension_status", "first"),
    ).reset_index()
    eligible = windows.loc[windows["stage_eligible"]].copy()
    if eligible.empty:
        participant_metadata["eligible_windows"] = 0
        participant_metadata["rejected_windows"] = 0
        participant_metadata["rejected_percentage"] = np.nan
        participant_metadata["rejection_reasons"] = "{}"
        return participant_metadata[columns]
    eligible["rejection_reasons"] = eligible["rejection_reasons"].map(
        lambda value: json.loads(value) if isinstance(value, str) else []
    )
    counts = eligible.groupby(
        keys, dropna=False, sort=True
    ).agg(
        eligible_windows=("window_id", "size"),
        rejected_windows=("signal_rejected", "sum"),
        rejection_reasons=(
            "rejection_reasons",
            lambda values: canonical_json(dict(sorted(Counter(
                reason for reasons in values for reason in reasons
            ).items()))),
        ),
    ).reset_index()
    result = participant_metadata.merge(counts, on=keys, how="left", validate="one_to_one")
    result[["eligible_windows", "rejected_windows"]] = result[
        ["eligible_windows", "rejected_windows"]
    ].fillna(0).astype(int)
    result["rejection_reasons"] = result["rejection_reasons"].fillna("{}")
    result["rejected_percentage"] = np.where(
        result["eligible_windows"] > 0,
        100.0 * result["rejected_windows"] / result["eligible_windows"],
        np.nan,
    )
    return result[columns]


def cohort_retention_summary(participants: pd.DataFrame) -> pd.DataFrame:
    """Calculate participant-level median, IQR, and maximum rejection rates."""
    columns = [
        "config_id", "signal", "participants", "median_rejected_percentage",
        "q25_rejected_percentage", "q75_rejected_percentage",
        "max_rejected_percentage",
    ]
    if participants.empty:
        return pd.DataFrame(columns=columns)
    return participants.groupby(["config_id", "signal"], dropna=False).agg(
        participants=("patient_id", "nunique"),
        median_rejected_percentage=("rejected_percentage", "median"),
        q25_rejected_percentage=("rejected_percentage", lambda values: values.quantile(0.25)),
        q75_rejected_percentage=("rejected_percentage", lambda values: values.quantile(0.75)),
        max_rejected_percentage=("rejected_percentage", "max"),
    ).reset_index()[columns]


def stage_retention_summary(windows: pd.DataFrame) -> pd.DataFrame:
    """Summarize per-participant rejection by pure W/REM/NREM stage group.

    Mixed-stage windows remain labelled Mixed and are excluded from these
    stage-specific denominators, rather than being counted in multiple stages.
    """
    columns = [
        "config_id", "patient_id", "signal", "stage_group", "eligible_windows",
        "rejected_windows", "rejected_percentage",
    ]
    if windows.empty:
        return pd.DataFrame(columns=columns)
    selected = windows.loc[
        windows["stage_eligible"] & windows["stage_group"].isin({"W", "REM", "NREM"})
    ]
    if selected.empty:
        return pd.DataFrame(columns=columns)
    summary = selected.groupby(
        ["config_id", "patient_id", "signal", "stage_group"], sort=True
    ).agg(
        eligible_windows=("window_id", "size"),
        rejected_windows=("signal_rejected", "sum"),
    ).reset_index()
    summary["rejected_percentage"] = (
        100.0 * summary["rejected_windows"] / summary["eligible_windows"]
    )
    return summary[columns]


def descriptive_rejection_groups(
    participants: pd.DataFrame,
    *,
    group_column: str,
) -> pd.DataFrame:
    """Describe participant-level rejection percentages without inferential tests."""
    if group_column not in participants:
        raise ValueError(f"Missing grouping column: {group_column}")
    selected = participants.dropna(subset=[group_column, "rejected_percentage"])
    if selected.empty:
        return pd.DataFrame(columns=[
            group_column, "signal", "participants", "median", "q25", "q75", "maximum",
        ])
    return selected.groupby([group_column, "signal"], dropna=False).agg(
        participants=("patient_id", "nunique"),
        median=("rejected_percentage", "median"),
        q25=("rejected_percentage", lambda values: values.quantile(0.25)),
        q75=("rejected_percentage", lambda values: values.quantile(0.75)),
        maximum=("rejected_percentage", "max"),
    ).reset_index()


def spearman_rejection_summary(participants: pd.DataFrame) -> pd.DataFrame:
    """Compute descriptive Spearman correlations with pairwise available data."""
    rows = []
    for signal, group in participants.groupby("signal", dropna=False):
        selected = group[["ahi", "rejected_percentage"]].dropna()
        rows.append({
            "signal": signal,
            "participants": int(len(selected)),
            "missing_ahi": int(group["ahi"].isna().sum()),
            "missing_rejection_percentage": int(group["rejected_percentage"].isna().sum()),
            "spearman_rho": (
                selected["ahi"].corr(selected["rejected_percentage"], method="spearman")
                if len(selected) >= 2 else np.nan
            ),
        })
    return pd.DataFrame(rows, columns=[
        "signal", "participants", "missing_ahi",
        "missing_rejection_percentage", "spearman_rho",
    ])


def plot_rejection_by_group(
    participants: pd.DataFrame,
    *,
    group_column: str,
    signal: str | None = None,
    title: str | None = None,
) -> tuple[Any, Any]:
    """Plot descriptive participant-level boxplots and individual observations."""
    import matplotlib.pyplot as plt

    if group_column not in participants:
        raise ValueError(f"Missing grouping column: {group_column}")
    frame = participants.dropna(subset=[group_column, "rejected_percentage"])
    if signal is not None:
        frame = frame.loc[frame["signal"] == signal]
    signals = list(dict.fromkeys(frame["signal"].tolist()))
    if not signals:
        figure, axis = plt.subplots(figsize=(7, 4))
        axis.text(0.5, 0.5, "No observations available", ha="center", va="center")
        axis.set_axis_off()
        return figure, axis
    figure, axes = plt.subplots(
        len(signals), 1, figsize=(8, 4 * len(signals)), squeeze=False
    )
    categories = list(dict.fromkeys(frame[group_column].astype(str).tolist()))
    for axis, signal_name in zip(axes[:, 0], signals):
        signal_rows = frame.loc[frame["signal"] == signal_name]
        values = [
            signal_rows.loc[
                signal_rows[group_column].astype(str) == category, "rejected_percentage"
            ].to_numpy(dtype=float)
            for category in categories
        ]
        nonempty = [(category, value) for category, value in zip(categories, values) if len(value)]
        if not nonempty:
            axis.set_axis_off()
            continue
        labels, plotted = zip(*nonempty)
        positions = np.arange(1, len(plotted) + 1)
        axis.boxplot(plotted, positions=positions, widths=0.55, showfliers=False)
        for position, sample in zip(positions, plotted):
            offsets = np.linspace(-0.08, 0.08, len(sample)) if len(sample) > 1 else [0]
            axis.scatter(position + offsets, sample, s=24, alpha=0.8)
            axis.text(position, max(sample) if len(sample) else 0,
                      f"n={len(sample)}", ha="center", va="bottom", fontsize=8)
        axis.set_xticks(positions, labels)
        axis.set_ylabel("Rejected eligible windows (%)")
        axis.set_title(signal_name)
        axis.grid(axis="y", alpha=0.25)
    figure.suptitle(title or f"Descriptive QC rejection by {group_column}")
    figure.tight_layout()
    return figure, axes


def file_sha256(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Hash a source file in bounded memory for safe output reuse checks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as stream:
        temporary = Path(stream.name)
        stream.write(text)
    os.replace(temporary, path)


def process_qc_cohort(
    repository: Any,
    patient_ids: Iterable[str],
    *,
    signal_names: Iterable[str],
    quality_config: QualityConfig,
    window_config: WindowConfig,
    output_dir: str | Path,
    configuration: Mapping[str, object],
    active_rejection_checks: Iterable[str] | Mapping[str, Iterable[str]] = (),
    included_stages: Iterable[str] = ELIGIBLE_STAGES,
    binary_ahi_threshold: float = 15.0,
    ahi_lower_threshold: float = 5.0,
    ahi_upper_threshold: float = 15.0,
    resume: bool = True,
    overwrite_mismatched: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Process patients one at a time and safely reuse matching CSV results.

    A per-patient manifest binds each output to both source-file contents and
    the complete supplied configuration. Mismatched existing results are not
    overwritten unless ``overwrite_mismatched=True``. Parquet is not required.
    """
    if not isinstance(resume, bool) or not isinstance(overwrite_mismatched, bool):
        raise ValueError("resume and overwrite_mismatched must be booleans")
    root = Path(output_dir)
    patient_ids = tuple(patient_ids)
    processing_repository = PatientRepository(
        repository.config, repository.psg_config
    )
    signal_names = tuple(dict.fromkeys(str(name).upper() for name in signal_names))
    included_stages = frozenset(included_stages)
    if isinstance(active_rejection_checks, Mapping):
        active_checks = {
            str(name): tuple(sorted(set(checks)))
            for name, checks in active_rejection_checks.items()
        }
    else:
        active_checks = {"*": tuple(sorted(set(active_rejection_checks)))}
    runtime_configuration = {
        "quality_config": quality_config,
        "window_config": window_config,
        "active_rejection_checks": active_checks,
        "included_stages": sorted(included_stages),
        "signals": list(signal_names),
        "binary_ahi_threshold": binary_ahi_threshold,
        "ahi_lower_threshold": ahi_lower_threshold,
        "ahi_upper_threshold": ahi_upper_threshold,
    }
    for key, expected in runtime_configuration.items():
        if key not in configuration or canonical_json(configuration[key]) != canonical_json(expected):
            raise ValueError(
                f"configuration[{key!r}] does not match the QC cohort processing arguments"
            )
    config_id = configuration_id(configuration)
    config_digest = hashlib.sha256(canonical_json({
        "configuration": configuration,
        "runtime": runtime_configuration,
    }).encode("utf-8")).hexdigest()
    metadata_path = Path(
        repository.config.participant_info_path
        or Path(repository.config.dataset_dir) / "participant_info.csv"
    )
    metadata_hash = file_sha256(metadata_path)
    configuration_path = root / "configuration.json"
    serialized_configuration = canonical_json({
        **configuration, "config_id": config_id,
    }) + "\n"
    if configuration_path.is_file():
        existing_configuration = configuration_path.read_text(encoding="utf-8")
        if existing_configuration != serialized_configuration:
            if not overwrite_mismatched:
                raise FileExistsError(
                    f"{configuration_path} contains a different configuration; "
                    "choose a new output directory or explicitly enable overwrite_mismatched"
                )
            _atomic_write_text(configuration_path, serialized_configuration)
    else:
        _atomic_write_text(configuration_path, serialized_configuration)
    windows_dir = root / "windows"
    windows_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    for patient_id in patient_ids:
        source_path = (
            Path(processing_repository.recording_dir)
            / f"{patient_id}{processing_repository.config.recording_suffix}"
        )
        if not source_path.is_file():
            raise FileNotFoundError(source_path)
        source_hash = file_sha256(source_path)
        destination = windows_dir / f"{patient_id}.csv"
        manifest_path = windows_dir / f"{patient_id}.manifest.json"
        manifest = {
            "patient_id": patient_id,
            "source_path": str(source_path.resolve()),
            "source_sha256": source_hash,
            "participant_info_path": str(metadata_path.resolve()),
            "participant_info_sha256": metadata_hash,
            "configuration_sha256": config_digest,
            "config_id": config_id,
            "format": "csv",
        }
        cached = False
        if resume and destination.is_file() and manifest_path.is_file():
            saved_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            cached = saved_manifest == manifest
        if cached:
            frames.append(pd.read_csv(destination))
            continue
        if (
            (destination.exists() or manifest_path.exists())
            and not overwrite_mismatched
        ):
            raise FileExistsError(
                f"Existing output for {patient_id} does not match the current "
                "source/configuration; choose a new output directory or explicitly "
                "enable overwrite_mismatched"
            )

        patient = processing_repository.get_patient(patient_id)
        data = evaluate_recording(
            patient.recording,
            patient_id=patient_id,
            signal_names=signal_names,
            quality_config=quality_config,
            window_config=window_config,
            config_id=config_id,
            active_rejection_checks=active_checks,
            included_stages=included_stages,
            ahi=patient.info.ahi,
            medical_history=patient.info.medical_history,
            binary_ahi_threshold=binary_ahi_threshold,
            ahi_lower_threshold=ahi_lower_threshold,
            ahi_upper_threshold=ahi_upper_threshold,
        )
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", newline="", dir=windows_dir, delete=False
        ) as stream:
            temporary = Path(stream.name)
            data.to_csv(stream, index=False)
        os.replace(temporary, destination)
        _atomic_write_text(manifest_path, canonical_json(manifest) + "\n")
        frames.append(data)

    all_windows = (
        pd.concat(frames, ignore_index=True)
        if frames else pd.DataFrame(columns=WINDOW_COLUMNS)
    )
    participant_summary = participant_retention_summary(all_windows)
    present = set(zip(
        participant_summary.get("patient_id", ()),
        participant_summary.get("signal", ()),
    ))
    empty_rows = []
    for patient_id in patient_ids:
        info = processing_repository.get_patient(patient_id).info
        ahi_binary, ahi_three = ahi_group_labels(
            info.ahi,
            binary_threshold=binary_ahi_threshold,
            lower_threshold=ahi_lower_threshold,
            upper_threshold=ahi_upper_threshold,
        )
        for signal_name in signal_names:
            if (patient_id, signal_name) not in present:
                empty_rows.append({
                    "config_id": config_id,
                    "patient_id": patient_id,
                    "signal": signal_name,
                    "eligible_windows": 0,
                    "rejected_windows": 0,
                    "rejected_percentage": np.nan,
                    "rejection_reasons": "{}",
                    "ahi": info.ahi,
                    "ahi_binary": ahi_binary,
                    "ahi_three_category": ahi_three,
                    "hypertension_status": extract_hypertension_status(
                        info.medical_history
                    ),
                })
    if empty_rows:
        participant_summary = pd.concat(
            [participant_summary, pd.DataFrame(empty_rows)], ignore_index=True
        )
    cohort_summary = cohort_retention_summary(participant_summary)
    _atomic_write_text(
        root / "patient_qc_summary.csv",
        participant_summary.to_csv(index=False),
    )
    _atomic_write_text(
        root / "cohort_qc_summary.csv",
        cohort_summary.to_csv(index=False),
    )
    return all_windows, participant_summary, cohort_summary
