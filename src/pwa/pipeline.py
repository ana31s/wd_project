"""Reuse finalized BVP inputs for PWA calibration and export."""

import json
import logging
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import pandas as pd

from src.config import ELIGIBLE_STAGES
from src.io.patient_repository import PatientRepository
from src.prv.analysis import PEAK_COLUMNS, BVPPeakDetector, PeakDetectionConfig
from src.prv.pipeline import _atomic_write_dataframe, _atomic_write_text, load_saved_bvp_qc_windows
from src.prv.segments import BVPContinuousSegment, BVPContinuousSegmentBuilder, _as_bool
from src.pwa.analysis import (
    BEAT_COLUMNS, EVENT_COLUMNS, PWA_FEATURE_COLUMNS, PWAConfig,
    detect_drops, measure_amplitudes, summarize_patient,
)
from src.quality.calibration import canonical_json, configuration_id, file_sha256

LOGGER = logging.getLogger(__name__)
ALGORITHM_VERSION = "1"


class PWAPipeline:
    """Read BVP QC and peak artifacts, then process one recording at a time."""

    def __init__(
        self,
        repository: PatientRepository,
        saved_bvp_qc_dir: str | Path,
        saved_prv_dir: str | Path,
    ) -> None:
        self.repository = repository
        self.qc_dir = Path(saved_bvp_qc_dir)
        self.prv_dir = Path(saved_prv_dir)
        qc_path = self.qc_dir / "configuration.json"
        qc = json.loads(qc_path.read_text(encoding="utf-8"))
        self.qc_config_id = qc["config_id"]
        self.qc_config_hash = file_sha256(qc_path)
        if set(qc["included_stages"]) != set(ELIGIBLE_STAGES):
            raise ValueError("PWA requires saved QC covering W, R, N1, N2, and N3")
        prv_path = self.prv_dir / "config.json"
        self.prv_config = json.loads(prv_path.read_text(encoding="utf-8"))
        self.prv_config_hash = file_sha256(prv_path)
        self.prv_config_id = self.prv_config["config_id"]
        identity = {key: value for key, value in self.prv_config.items() if key != "config_id"}
        if (
            self.prv_dir.name != self.prv_config_id
            or configuration_id(identity) != self.prv_config_id
            or self.prv_config["source_bvp_qc_config_id"] != self.qc_config_id
        ):
            raise ValueError("Saved PRV configuration does not match its directory or BVP QC")
        self.detector = BVPPeakDetector(PeakDetectionConfig(**self.prv_config["peak_detection"]))
        data = repository.config
        root = Path(data.dataset_dir)
        self.recording_dir = Path(data.recording_dir or root / "data_64Hz")
        self.participant_info_path = Path(data.participant_info_path or root / "participant_info.csv")

    def _configuration(self, config: PWAConfig) -> dict:
        return {
            "algorithm_version": ALGORITHM_VERSION,
            "settings": asdict(config),
            "source_bvp_qc_config_id": self.qc_config_id,
            "source_bvp_qc_config_sha256": self.qc_config_hash,
            "source_prv_config_id": self.prv_config_id,
            "source_prv_config_sha256": self.prv_config_hash,
            "peak_detection_config_id": configuration_id({
                "peak_detection": self.prv_config["peak_detection"],
                "software_versions": self.prv_config["software_versions"],
            }),
            "peak_detection": self.prv_config["peak_detection"],
            "peak_software_versions": self.prv_config["software_versions"],
            "software_versions": {name: version(name) for name in ("numpy", "pandas")},
            "included_stages": sorted(ELIGIBLE_STAGES),
            "storage_sampling_rate": self.repository.config.storage_sampling_rate,
        }

    def load_participant(
        self, patient_id: str,
    ) -> tuple[tuple[BVPContinuousSegment, ...], pd.DataFrame, float, dict]:
        """Rebuild raw segments and load verified PRV peaks, or detect missing peaks once."""
        if not patient_id or Path(patient_id).name != patient_id or patient_id in {".", ".."}:
            raise ValueError("Expected a nonempty participant ID without path components")
        source_path = self.recording_dir / f"{patient_id}{self.repository.config.recording_suffix}"
        qc, context = load_saved_bvp_qc_windows(
            self.qc_dir, patient_id, recording_path=source_path,
            participant_info_path=self.participant_info_path,
        )
        if context["config_id"] != self.qc_config_id or context["configuration_sha256"] != self.qc_config_hash:
            raise ValueError("Saved BVP QC configuration changed during the run")
        eligible = qc.loc[qc["signal"].str.upper().eq("BVP") & qc["stage_eligible"].map(_as_bool)]
        compositions = eligible["stage_composition"].map(json.loads)
        if any(not composition or not set(composition) <= ELIGIBLE_STAGES for composition in compositions):
            raise ValueError("Saved BVP QC marks an excluded or unknown stage eligible")
        eligible_seconds = float((eligible["end_s"] - eligible["start_s"]).sum())
        signal = self.repository.get_patient(patient_id).recording.get_signal("BVP")
        segments = BVPContinuousSegmentBuilder().build(signal, qc, participant_id=patient_id)
        inputs = {
            "participant_id": patient_id,
            "source_sha256": context["source_sha256"],
            "participant_info_sha256": context["participant_info_sha256"],
            "source_qc_config_id": context["config_id"],
            "source_qc_configuration_sha256": context["configuration_sha256"],
            "source_qc_windows_sha256": context["windows_sha256"],
            "source_qc_manifest_sha256": context["manifest_sha256"],
            "prv_config_id": self.prv_config_id,
        }
        peaks_path = self.prv_dir / "peaks" / f"{patient_id}.csv"
        manifest_path = self.prv_dir / "manifests" / f"{patient_id}.json"
        if peaks_path.exists() or manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            peaks_hash = file_sha256(peaks_path)
            if (
                any(manifest.get(key) != value for key, value in inputs.items())
                or manifest.get("output_sha256", {}).get("peaks") != peaks_hash
            ):
                raise ValueError(f"Saved PRV peaks are stale or corrupt for {patient_id}")
            peaks = pd.read_csv(
                peaks_path, float_precision="round_trip", keep_default_na=False,
                dtype={"participant_id": str, "segment_id": str, "peak_id": str},
            )
            inputs.update(peak_source="saved_prv", peak_csv_sha256=peaks_hash)
        else:
            detector_version = self.prv_config["software_versions"]["neurokit2"]
            if segments and version("neurokit2") != detector_version:
                raise ValueError(f"Uncached peak detection requires NeuroKit2 {detector_version}")
            detected = [self.detector.detect(segment).peak_table for segment in segments]
            peaks = pd.concat(detected, ignore_index=True) if detected else pd.DataFrame(columns=PEAK_COLUMNS)
            inputs.update(peak_source="detected_with_saved_config")
        if (
            not set(PEAK_COLUMNS) <= set(peaks.columns)
            or not peaks["participant_id"].eq(patient_id).all()
            or not set(peaks["segment_id"]) <= {segment.segment_id for segment in segments}
        ):
            raise ValueError("Peak table does not match participant or continuous segments")
        return segments, peaks, eligible_seconds, inputs

    @staticmethod
    def analyze(
        segments: tuple[BVPContinuousSegment, ...], peaks: pd.DataFrame, config: PWAConfig,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        peak_groups = dict(tuple(peaks.groupby("segment_id", sort=False)))
        beats = [
            measure_amplitudes(
                segment, peak_groups.get(segment.segment_id, peaks.iloc[:0]), config.amplitude,
                maximum_beat_gap_s=config.drop.maximum_beat_gap_s,
            )
            for segment in segments
        ]
        nonempty = [frame for frame in beats if not frame.empty]
        beat_table = pd.concat(nonempty, ignore_index=True) if nonempty else pd.DataFrame(columns=BEAT_COLUMNS)
        return detect_drops(beat_table, config.drop)

    def calibrate(
        self, patient_ids: list[str] | tuple[str, ...], configurations: dict[str, PWAConfig],
        *, output_dir: str | Path,
    ) -> pd.DataFrame:
        """Compare settings with one raw BVP load and one peak lookup per participant."""
        if not configurations:
            raise ValueError("Provide at least one named PWA configuration")
        target = Path(output_dir)
        self._validate_output_dir(target)
        summary, _, manifests = self._run(patient_ids, configurations)
        _atomic_write_dataframe(target / "configuration_comparison.csv", summary)
        _atomic_write_text(target / "calibration_manifest.json", canonical_json({
            "configurations": {name: self._configuration(config)
                               for name, config in configurations.items()},
            "requested_patient_ids": list(patient_ids),
            "patients": manifests,
        }) + "\n")
        return summary

    def process_cohort(
        self, patient_ids: list[str] | tuple[str, ...], config: PWAConfig, *,
        output_root: str | Path,
    ) -> tuple[Path, pd.DataFrame, pd.DataFrame]:
        """Save one set of PWA outputs without writing to the existing PRV run."""
        configuration = self._configuration(config)
        config_id = configuration_id(configuration)
        root = Path(output_root) / config_id
        self._validate_output_dir(root)
        _atomic_write_text(root / "config.json", canonical_json({
            **configuration, "config_id": config_id,
        }) + "\n")
        diagnostics, features, manifests = self._run(patient_ids, {"final": config}, output_dir=root)
        diagnostics = diagnostics.drop(columns=list(PWA_FEATURE_COLUMNS) + ["configuration"])
        _atomic_write_dataframe(root / "patient_pwa_features.csv", features)
        _atomic_write_dataframe(root / "pwa_qc_summary.csv", diagnostics)
        _atomic_write_text(root / "input_manifest.json", canonical_json({
            "patients": manifests, "requested_patient_ids": list(patient_ids),
        }) + "\n")
        return root, features, diagnostics

    def _validate_output_dir(self, path: Path) -> None:
        for protected in (self.prv_dir, self.qc_dir, self.recording_dir,
                          Path(self.repository.config.dataset_dir)):
            if path.resolve().is_relative_to(protected.resolve()):
                raise ValueError("PWA outputs must be outside raw data, QC, and PRV input directories")

    def _run(
        self, patient_ids: list[str] | tuple[str, ...], configurations: dict[str, PWAConfig],
        *, output_dir: Path | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
        if not patient_ids or len(set(patient_ids)) != len(patient_ids):
            raise ValueError("Provide a nonempty list of unique participant IDs")
        summaries = []
        feature_rows = []
        manifests = {}
        for patient_id in patient_ids:
            try:
                segments, peaks, eligible_seconds, inputs = self.load_participant(patient_id)
            except (OSError, ValueError, KeyError, RuntimeError) as exc:
                LOGGER.warning("Could not load PWA inputs for %s: %s", patient_id, exc)
                failure = str(exc)
            else:
                failure = None
                manifests[patient_id] = {**inputs, "completed_configurations": []}
            for name, config in configurations.items():
                error = failure
                if error is None:
                    try:
                        beats, events = self.analyze(segments, peaks, config)
                    except (ValueError, KeyError) as exc:
                        LOGGER.warning("PWA analysis failed for %s (%s): %s", patient_id, name, exc)
                        error = str(exc)
                if error is None:
                    features, diagnostics = summarize_patient(patient_id, beats, events, eligible_seconds, config)
                    completed = manifests[patient_id]["completed_configurations"]
                    completed.append(name)
                    if output_dir is not None:
                        beat_path = output_dir / "beat_amplitudes" / f"{patient_id}.csv"
                        event_path = output_dir / "events" / f"{patient_id}.csv"
                        _atomic_write_dataframe(beat_path, beats)
                        _atomic_write_dataframe(event_path, events)
                        manifests[patient_id]["output_sha256"] = {
                            "beat_amplitudes": file_sha256(beat_path),
                            "events": file_sha256(event_path),
                        }
                else:
                    features = {"patient_id": patient_id, **dict.fromkeys(PWA_FEATURE_COLUMNS, float("nan"))}
                    diagnostics = {"patient_id": patient_id, "status": "failed"}
                feature_rows.append(features)
                summaries.append({**diagnostics, **features, "configuration": name, "error": error})
            # Do not carry raw waveform views into the next participant's load.
            segments = peaks = None
        diagnostic_fields = summarize_patient(
            "", pd.DataFrame(columns=[*BEAT_COLUMNS, "analyzable_seconds"]),
            pd.DataFrame(columns=EVENT_COLUMNS), 0, PWAConfig(),
        )[1]
        return (
            pd.DataFrame(summaries, columns=[*diagnostic_fields, *PWA_FEATURE_COLUMNS, "configuration", "error"]),
            pd.DataFrame(feature_rows), manifests,
        )
