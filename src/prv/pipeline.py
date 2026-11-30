"""Reusable calibration and full-cohort BVP-derived PRV processing."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.prv.aggregation import PatientPRVAggregation, PRVPatientAggregator
from src.prv.analysis import (
    PPI_COLUMNS,
    PEAK_COLUMNS,
    WINDOW_COLUMNS,
    BVPPeakDetector,
    PPIQualityConfig,
    PPIQualityController,
    PRVFeatureExtractor,
    PRVWindowConfig,
    PRVWindowGenerator,
    PeakDetectionConfig,
    detected_peak_tables,
)
from src.prv.segments import BVPContinuousSegmentBuilder
from src.quality.calibration import canonical_json, configuration_id, file_sha256


@dataclass(frozen=True)
class PRVCohortResults:
    config_id: str
    output_dir: Path
    peaks: pd.DataFrame
    ppis: pd.DataFrame
    windows: pd.DataFrame
    segments: pd.DataFrame
    patient_features: pd.DataFrame
    patient_diagnostics: pd.DataFrame


@dataclass(frozen=True)
class PRVCalibrationResults:
    peaks: pd.DataFrame
    ppis: pd.DataFrame
    windows: pd.DataFrame
    segments: pd.DataFrame
    patient_features: pd.DataFrame
    patient_diagnostics: pd.DataFrame
    comparison: pd.DataFrame


def load_saved_bvp_qc_windows(
    qc_results_dir: str | Path,
    patient_id: str,
    *,
    recording_path: str | Path,
    participant_info_path: str | Path,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Load and validate saved final-QC results without running QC again."""
    root = Path(qc_results_dir)
    if Path(patient_id).name != patient_id:
        raise ValueError("participant IDs must not contain a path")
    config_path = root / "configuration.json"
    windows_path = root / "windows" / f"{patient_id}.csv"
    manifest_path = root / "windows" / f"{patient_id}.manifest.json"
    for path in (config_path, windows_path, manifest_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    configuration = json.loads(config_path.read_text(encoding="utf-8"))
    config_id = configuration.get("config_id")
    if not isinstance(config_id, str) or not config_id:
        raise ValueError(f"{config_path} has no configuration ID")
    if root.name != config_id:
        raise ValueError(
            f"QC result directory {root} does not match config ID {config_id!r}"
        )
    if "BVP" not in {str(name).upper() for name in configuration.get("signals", ())}:
        raise ValueError("Saved final-QC configuration did not include BVP")
    window_config = configuration.get("window_config", {})
    duration = float(window_config.get("duration_seconds", 0))
    step = float(window_config.get("step_seconds", 0))
    if not (
        abs(duration - 30.0) <= 1e-8
        and abs(step - 30.0) <= 1e-8
    ):
        raise ValueError("PRV requires saved non-overlapping 30-second BVP QC windows")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("patient_id") != patient_id or manifest.get("config_id") != config_id:
        raise ValueError(f"{manifest_path} does not match patient/configuration")
    if manifest.get("source_sha256") != file_sha256(recording_path):
        raise ValueError(
            f"Saved BVP QC for {patient_id} is stale relative to its source recording"
        )
    if manifest.get("participant_info_sha256") != file_sha256(participant_info_path):
        raise ValueError(
            f"Saved BVP QC for {patient_id} is stale relative to participant metadata"
        )
    rows = pd.read_csv(windows_path)
    if "config_id" not in rows or (
        not rows.empty and set(rows["config_id"].dropna().astype(str)) != {config_id}
    ):
        raise ValueError(f"{windows_path} contains a different QC configuration ID")
    if "patient_id" not in rows or (
        not rows.empty and set(rows["patient_id"].dropna().astype(str)) != {patient_id}
    ):
        raise ValueError(f"{windows_path} contains rows for a different participant")
    manifest_context = {
        "config_id": config_id,
        "configuration_sha256": hashlib.sha256(
            config_path.read_bytes()
        ).hexdigest(),
        "windows_sha256": file_sha256(windows_path),
        "source_sha256": manifest["source_sha256"],
        "participant_info_sha256": manifest["participant_info_sha256"],
        "manifest_sha256": file_sha256(manifest_path),
    }
    return rows, manifest_context


def process_prv_cohort(
    repository: Any,
    patient_ids: tuple[str, ...] | list[str],
    *,
    saved_bvp_qc_dir: str | Path,
    output_root: str | Path,
    peak_config: PeakDetectionConfig | None = None,
    ppi_config: PPIQualityConfig | None = None,
    window_config: PRVWindowConfig | None = None,
    resume: bool = True,
    overwrite_mismatched: bool = False,
) -> PRVCohortResults:
    """Reuse final BVP QC artifacts and process one participant at a time."""
    if not isinstance(resume, bool) or not isinstance(overwrite_mismatched, bool):
        raise ValueError("resume and overwrite_mismatched must be booleans")
    identifiers = tuple(str(value) for value in patient_ids)
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("patient_ids must be unique")
    if any(Path(patient_id).name != patient_id for patient_id in identifiers):
        raise ValueError("participant IDs must not contain a path")
    peak_config = peak_config or PeakDetectionConfig()
    ppi_config = ppi_config or PPIQualityConfig()
    window_config = window_config or PRVWindowConfig()
    qc_root = Path(saved_bvp_qc_dir)
    qc_configuration_path = qc_root / "configuration.json"
    if not qc_configuration_path.is_file():
        raise FileNotFoundError(qc_configuration_path)
    qc_configuration = json.loads(qc_configuration_path.read_text(encoding="utf-8"))
    qc_config_id = qc_configuration.get("config_id")
    if not isinstance(qc_config_id, str):
        raise ValueError("Saved BVP QC configuration has no config_id")

    prv_configuration, prv_config_id = build_prv_configuration(
        qc_config_id, peak_config, ppi_config, window_config
    )
    root = Path(output_root) / prv_config_id
    root.mkdir(parents=True, exist_ok=True)
    configuration_path = root / "config.json"
    serialized_config = canonical_json({
        **prv_configuration, "config_id": prv_config_id,
    }) + "\n"
    if configuration_path.is_file():
        existing_config = configuration_path.read_text(encoding="utf-8")
        if existing_config != serialized_config and not overwrite_mismatched:
            raise FileExistsError(
                f"{configuration_path} has a different configuration; "
                "select a fresh output directory or enable overwrite_mismatched"
            )
    _atomic_write_text(configuration_path, serialized_config)

    detector = BVPPeakDetector(peak_config)
    segment_builder = BVPContinuousSegmentBuilder(qc_window_seconds=30.0)
    window_generator = PRVWindowGenerator(window_config)
    ppi_controller = PPIQualityController(ppi_config)
    feature_extractor = PRVFeatureExtractor(ppi_config)
    output_frames: dict[str, list[pd.DataFrame]] = {
        "peaks": [], "ppis": [], "windows": [], "segments": [],
    }
    repository_root = Path(repository.config.dataset_dir)
    recording_dir = Path(repository.config.recording_dir or repository_root / "data_64Hz")
    participant_info_path = Path(
        repository.config.participant_info_path or repository_root / "participant_info.csv"
    )
    for patient_id in identifiers:
        source_path = recording_dir / f"{patient_id}{repository.config.recording_suffix}"
        qc_rows, qc_manifest = load_saved_bvp_qc_windows(
            qc_root,
            patient_id,
            recording_path=source_path,
            participant_info_path=participant_info_path,
        )
        input_manifest = {
            "participant_id": patient_id,
            "source_sha256": qc_manifest["source_sha256"],
            "participant_info_sha256": qc_manifest["participant_info_sha256"],
            "source_qc_config_id": qc_manifest["config_id"],
            "source_qc_configuration_sha256": qc_manifest["configuration_sha256"],
            "source_qc_windows_sha256": qc_manifest["windows_sha256"],
            "source_qc_manifest_sha256": qc_manifest["manifest_sha256"],
            "prv_config_id": prv_config_id,
        }
        cached = _load_cached_patient(root, patient_id, input_manifest) if resume else None
        if cached is not None:
            for name, frame in cached.items():
                output_frames[name].append(frame)
            continue

        patient = repository.get_patient(patient_id)
        signal = patient.recording.get_signal("BVP")
        segments = segment_builder.build(
            signal, qc_rows, participant_id=patient_id
        )
        detection_results = [detector.detect(segment) for segment in segments]
        peak_table, ppi_table = detected_peak_tables(detection_results)
        ppi_table = ppi_controller.assess(ppi_table)
        all_window_rows = []
        segment_rows = []
        for segment, detection in zip(segments, detection_results):
            segment_windows = window_generator.generate(segment)
            assigned_ppis = window_generator.assign_intervals(
                ppi_table.loc[ppi_table["segment_id"].eq(segment.segment_id)],
                segment_windows,
            )
            if not assigned_ppis.empty:
                ppi_table.loc[assigned_ppis.index, "assigned_window_id"] = (
                    assigned_ppis["assigned_window_id"]
                )
            segment_rows.append({
                "participant_id": patient_id,
                "segment_id": segment.segment_id,
                "start_s": segment.start_s,
                "end_s": segment.end_s,
                "duration_s": segment.duration_seconds,
                "sample_count": segment.n_samples,
                "qc_window_ids": json.dumps(segment.qc_window_ids),
                "stages": json.dumps(segment.stages),
                "detector_status": detection.status,
                "detector_reason": detection.reason,
                "detected_peaks": len(detection.peak_table),
                "detected_ppi": len(detection.ppi_table),
                "eligible_prv_windows": sum(window.eligible for window in segment_windows),
            })
            for window in segment_windows:
                qc_result = ppi_controller.evaluate_window(window, assigned_ppis)
                selected_ppis = assigned_ppis.loc[
                    assigned_ppis["assigned_window_id"].eq(window.window_id)
                ] if not assigned_ppis.empty else assigned_ppis
                all_window_rows.append(
                    feature_extractor.extract(qc_result, selected_ppis)
                )
        windows = pd.DataFrame(all_window_rows, columns=WINDOW_COLUMNS)
        segments_frame = pd.DataFrame(segment_rows, columns=[
            "participant_id", "segment_id", "start_s", "end_s", "duration_s",
            "sample_count", "qc_window_ids", "stages", "detector_status",
            "detector_reason", "detected_peaks", "detected_ppi",
            "eligible_prv_windows",
        ])
        patient_tables = {
            "peaks": peak_table,
            "ppis": ppi_table,
            "windows": windows,
            "segments": segments_frame,
        }
        _save_patient_tables(
            root,
            patient_id,
            input_manifest,
            patient_tables,
            overwrite=overwrite_mismatched,
        )
        for name, frame in patient_tables.items():
            output_frames[name].append(frame)

    combined = {
        name: (
            pd.concat(frames, ignore_index=True)
            if frames else _empty_table(name)
        )
        for name, frames in output_frames.items()
    }
    aggregation: PatientPRVAggregation = PRVPatientAggregator().aggregate(
        list(identifiers),
        combined["windows"],
        combined["ppis"],
        combined["peaks"],
    )
    _atomic_write_dataframe(root / "patient_prv_features.csv", aggregation.features)
    _atomic_write_dataframe(root / "prv_qc_summary.csv", aggregation.diagnostics)
    return PRVCohortResults(
        config_id=prv_config_id,
        output_dir=root,
        peaks=combined["peaks"],
        ppis=combined["ppis"],
        windows=combined["windows"],
        segments=combined["segments"],
        patient_features=aggregation.features,
        patient_diagnostics=aggregation.diagnostics,
    )


def build_prv_configuration(
    source_bvp_qc_config_id: str,
    peak_config: PeakDetectionConfig,
    ppi_config: PPIQualityConfig,
    window_config: PRVWindowConfig,
) -> tuple[dict[str, object], str]:
    """Create the reproducible PRV config payload and its deterministic ID."""
    if (
        not isinstance(source_bvp_qc_config_id, str)
        or not source_bvp_qc_config_id.strip()
    ):
        raise ValueError("source_bvp_qc_config_id must be nonempty")
    if not isinstance(peak_config, PeakDetectionConfig):
        raise TypeError("peak_config must be a PeakDetectionConfig")
    if not isinstance(ppi_config, PPIQualityConfig):
        raise TypeError("ppi_config must be a PPIQualityConfig")
    if not isinstance(window_config, PRVWindowConfig):
        raise TypeError("window_config must be a PRVWindowConfig")
    configuration = {
        "source_bvp_qc_config_id": source_bvp_qc_config_id,
        "peak_detection": asdict(peak_config),
        "ppi_quality": asdict(ppi_config),
        "prv_window": asdict(window_config),
        "software_versions": {"neurokit2": version("neurokit2")},
    }
    return configuration, configuration_id(configuration)


def save_prv_configuration(
    saved_bvp_qc_dir: str | Path,
    output_root: str | Path,
    *,
    peak_config: PeakDetectionConfig | None = None,
    ppi_config: PPIQualityConfig | None = None,
    window_config: PRVWindowConfig | None = None,
    overwrite_mismatched: bool = False,
) -> tuple[str, Path]:
    """Save selected PRV settings without starting full-cohort processing."""
    if not isinstance(overwrite_mismatched, bool):
        raise ValueError("overwrite_mismatched must be a boolean")
    qc_config_path = Path(saved_bvp_qc_dir) / "configuration.json"
    if not qc_config_path.is_file():
        raise FileNotFoundError(qc_config_path)
    qc_config_id = json.loads(qc_config_path.read_text(encoding="utf-8")).get("config_id")
    if not isinstance(qc_config_id, str) or not qc_config_id:
        raise ValueError(f"{qc_config_path} has no configuration ID")
    configuration, config_id = build_prv_configuration(
        qc_config_id,
        peak_config or PeakDetectionConfig(),
        ppi_config or PPIQualityConfig(),
        window_config or PRVWindowConfig(),
    )
    target = Path(output_root) / config_id / "config.json"
    serialized = canonical_json({**configuration, "config_id": config_id}) + "\n"
    if target.is_file() and target.read_text(encoding="utf-8") != serialized:
        if not overwrite_mismatched:
            raise FileExistsError(f"Refusing to overwrite different PRV config: {target}")
    _atomic_write_text(target, serialized)
    return config_id, target


def calibrate_prv_subset(
    repository: Any,
    patient_ids: tuple[str, ...] | list[str],
    *,
    saved_bvp_qc_dir: str | Path,
    ppi_configurations: dict[str, PPIQualityConfig],
    peak_config: PeakDetectionConfig | None = None,
    window_config: PRVWindowConfig | None = None,
) -> PRVCalibrationResults:
    """Compare PPI-QC configurations while detecting peaks once per participant."""
    identifiers = tuple(str(value) for value in patient_ids)
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("patient_ids must be unique")
    if not ppi_configurations or any(not name for name in ppi_configurations):
        raise ValueError("Provide at least one named PPI-QC configuration")
    if len(ppi_configurations) != len(set(ppi_configurations)):
        raise ValueError("PPI-QC configuration names must be unique")
    peak_config = peak_config or PeakDetectionConfig()
    window_config = window_config or PRVWindowConfig()
    detector = BVPPeakDetector(peak_config)
    segment_builder = BVPContinuousSegmentBuilder(qc_window_seconds=30.0)
    window_generator = PRVWindowGenerator(window_config)
    all_peaks: list[pd.DataFrame] = []
    ppi_by_configuration: dict[str, list[pd.DataFrame]] = {
        name: [] for name in ppi_configurations
    }
    window_by_configuration: dict[str, list[pd.DataFrame]] = {
        name: [] for name in ppi_configurations
    }
    segment_rows = []

    repository_root = Path(repository.config.dataset_dir)
    recording_dir = Path(repository.config.recording_dir or repository_root / "data_64Hz")
    participant_info_path = Path(
        repository.config.participant_info_path or repository_root / "participant_info.csv"
    )
    for patient_id in identifiers:
        source_path = recording_dir / f"{patient_id}{repository.config.recording_suffix}"
        qc_rows, _ = load_saved_bvp_qc_windows(
            saved_bvp_qc_dir,
            patient_id,
            recording_path=source_path,
            participant_info_path=participant_info_path,
        )
        patient = repository.get_patient(patient_id)
        signal = patient.recording.get_signal("BVP")
        segments = segment_builder.build(signal, qc_rows, participant_id=patient_id)
        detections = [detector.detect(segment) for segment in segments]
        peak_table, raw_ppis = detected_peak_tables(detections)
        all_peaks.append(peak_table)
        patient_windows = []
        patient_segment_rows = []
        for segment, detection in zip(segments, detections):
            segment_windows = window_generator.generate(segment)
            patient_windows.extend(segment_windows)
            complete_window_duration = sum(
                item.duration_seconds for item in segment_windows if item.eligible
            )
            patient_segment_rows.append({
                "participant_id": patient_id,
                "segment_id": segment.segment_id,
                "start_s": segment.start_s,
                "end_s": segment.end_s,
                "duration_s": segment.duration_seconds,
                "sample_count": segment.n_samples,
                "qc_window_count": len(segment.qc_window_ids),
                "qc_window_ids": json.dumps(segment.qc_window_ids),
                "stages": json.dumps(segment.stages),
                "detector_status": detection.status,
                "detector_reason": detection.reason,
                "detected_peaks": len(detection.peak_table),
                "detected_ppi": len(detection.ppi_table),
                "eligible_prv_windows": sum(item.eligible for item in segment_windows),
                "prv_available_duration_s": complete_window_duration,
                "prv_available_duration_percentage": (
                    100.0 * complete_window_duration / segment.duration_seconds
                    if segment.duration_seconds else np.nan
                ),
            })
        segment_rows.extend(patient_segment_rows)
        for name, config in ppi_configurations.items():
            controller = PPIQualityController(config)
            extractor = PRVFeatureExtractor(config)
            assessed = controller.assess(raw_ppis)
            window_rows = []
            for segment in segments:
                segment_windows = tuple(
                    item for item in patient_windows
                    if item.segment_id == segment.segment_id
                )
                assigned = window_generator.assign_intervals(
                    assessed.loc[assessed["segment_id"].eq(segment.segment_id)],
                    segment_windows,
                )
                if not assigned.empty:
                    assessed.loc[assigned.index, "assigned_window_id"] = (
                        assigned["assigned_window_id"]
                    )
                for window in segment_windows:
                    quality_row = controller.evaluate_window(window, assigned)
                    selected = assigned.loc[
                        assigned["assigned_window_id"].eq(window.window_id)
                    ] if not assigned.empty else assigned
                    window_rows.append(extractor.extract(quality_row, selected))
            ppi_by_configuration[name].append(
                assessed.assign(configuration=name)
            )
            window_by_configuration[name].append(pd.DataFrame(
                window_rows,
                columns=(*WINDOW_COLUMNS, "configuration"),
            ).assign(configuration=name))
        del signal, patient, detections

    peaks = pd.concat(all_peaks, ignore_index=True) if all_peaks else pd.DataFrame(
        columns=PEAK_COLUMNS
    )
    combined_ppis = []
    combined_windows = []
    feature_rows = []
    diagnostic_rows = []
    comparison_rows = []
    for name in ppi_configurations:
        ppis = (
            pd.concat(ppi_by_configuration[name], ignore_index=True)
            if ppi_by_configuration[name] else pd.DataFrame()
        )
        windows = (
            pd.concat(window_by_configuration[name], ignore_index=True)
            if window_by_configuration[name] else pd.DataFrame()
        )
        aggregated = PRVPatientAggregator().aggregate(
            list(identifiers), windows, ppis, peaks
        )
        combined_ppis.append(ppis)
        combined_windows.append(windows)
        feature_rows.append(aggregated.features.assign(configuration=name))
        diagnostic_rows.append(aggregated.diagnostics.assign(configuration=name))
        eligible = windows.loc[windows["eligible"]] if not windows.empty else windows
        accepted = eligible.loc[eligible["window_accepted"]] if not eligible.empty else eligible
        status_counts = ppis["quality_status"].value_counts() if not ppis.empty else {}
        comparison_rows.append({
            "configuration": name,
            "peak_count": int(len(peaks)),
            "ppi_count": int(len(ppis)),
            "invalid_ppi_count": int(status_counts.get("invalid", 0)),
            "invalid_ppi_percentage": (
                100.0 * status_counts.get("invalid", 0) / len(ppis) if len(ppis) else np.nan
            ),
            "suspicious_ppi_count": int(status_counts.get("suspicious", 0)),
            "suspicious_ppi_percentage": (
                100.0 * status_counts.get("suspicious", 0) / len(ppis) if len(ppis) else np.nan
            ),
            "eligible_prv_windows": int(len(eligible)),
            "accepted_prv_windows": int(eligible["window_accepted"].sum())
            if not eligible.empty else 0,
            "rejected_prv_windows": int(len(eligible) - len(accepted)),
            "rejected_prv_window_percentage": (
                100.0 * (len(eligible) - len(accepted)) / len(eligible)
                if len(eligible) else np.nan
            ),
            "participants_with_rmssd": int(aggregated.features["bvp_prv_rmssd_median_ms"].notna().sum()),
            "participants_with_sdnn": int(aggregated.features["bvp_prv_sdnn_median_ms"].notna().sum()),
            "median_patient_rmssd_ms": aggregated.features["bvp_prv_rmssd_median_ms"].median(),
            "median_patient_sdnn_ms": aggregated.features["bvp_prv_sdnn_median_ms"].median(),
        })
    return PRVCalibrationResults(
        peaks=peaks,
        ppis=pd.concat(combined_ppis, ignore_index=True) if combined_ppis else pd.DataFrame(),
        windows=pd.concat(combined_windows, ignore_index=True) if combined_windows else pd.DataFrame(),
        segments=pd.DataFrame(segment_rows),
        patient_features=pd.concat(feature_rows, ignore_index=True) if feature_rows else pd.DataFrame(),
        patient_diagnostics=pd.concat(diagnostic_rows, ignore_index=True) if diagnostic_rows else pd.DataFrame(),
        comparison=pd.DataFrame(comparison_rows),
    )


def _empty_table(name: str) -> pd.DataFrame:
    if name == "peaks":
        return pd.DataFrame(columns=PEAK_COLUMNS)
    if name == "ppis":
        return pd.DataFrame(columns=(*PPI_COLUMNS, "quality_status", "qc_reasons", "assigned_window_id"))
    if name == "windows":
        return pd.DataFrame(columns=WINDOW_COLUMNS)
    return pd.DataFrame(columns=[
        "participant_id", "segment_id", "start_s", "end_s", "duration_s",
        "sample_count", "qc_window_ids", "stages", "detector_status",
        "detector_reason", "detected_peaks", "detected_ppi",
        "eligible_prv_windows",
    ])


def _patient_paths(root: Path, patient_id: str) -> dict[str, Path]:
    return {
        "peaks": root / "peaks" / f"{patient_id}.csv",
        "ppis": root / "ppi" / f"{patient_id}.csv",
        "windows": root / "windows" / f"{patient_id}.csv",
        "segments": root / "segments" / f"{patient_id}.csv",
        "manifest": root / "manifests" / f"{patient_id}.json",
    }


def _load_cached_patient(
    root: Path,
    patient_id: str,
    input_manifest: dict[str, object],
) -> dict[str, pd.DataFrame] | None:
    paths = _patient_paths(root, patient_id)
    if not all(path.is_file() for name, path in paths.items() if name != "manifest"):
        return None
    manifest_path = paths["manifest"]
    if not manifest_path.is_file():
        return None
    saved = json.loads(manifest_path.read_text(encoding="utf-8"))
    if any(saved.get(key) != value for key, value in input_manifest.items()):
        return None
    hashes = saved.get("output_sha256", {})
    if any(hashes.get(name) != file_sha256(path)
           for name, path in paths.items() if name != "manifest"):
        return None
    return {
        name: pd.read_csv(path)
        for name, path in paths.items() if name != "manifest"
    }


def _save_patient_tables(
    root: Path,
    patient_id: str,
    input_manifest: dict[str, object],
    tables: dict[str, pd.DataFrame],
    *,
    overwrite: bool,
) -> None:
    paths = _patient_paths(root, patient_id)
    existing = [path for path in paths.values() if path.exists()]
    # A same-config output that does not have a valid manifest is stale and
    # must not be silently overwritten.
    if existing:
        saved = None
        if paths["manifest"].is_file():
            saved = json.loads(paths["manifest"].read_text(encoding="utf-8"))
        if not overwrite and (
            saved is None
            or any(saved.get(key) != value for key, value in input_manifest.items())
        ):
            raise FileExistsError(
                f"Existing PRV output for {patient_id} is stale or incomplete"
            )
    for name, frame in tables.items():
        _atomic_write_dataframe(paths[name], frame)
    manifest = {
        **input_manifest,
        "output_sha256": {
            name: file_sha256(path)
            for name, path in paths.items() if name != "manifest"
        },
    }
    _atomic_write_text(paths["manifest"], canonical_json(manifest) + "\n")


def _atomic_write_dataframe(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", newline="", dir=path.parent, delete=False
    ) as stream:
        temporary = Path(stream.name)
        frame.to_csv(stream, index=False)
    os.replace(temporary, path)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as stream:
        temporary = Path(stream.name)
        stream.write(text)
    os.replace(temporary, path)
