"""Generate a pooled patient feature matrix from finalized DREAMT artifacts."""

import hashlib
import json
import operator
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import ELIGIBLE_STAGES, FeatureConfig, QualityConfig
from src.features.controller import FeatureExtractionController
from src.models.patient_info import extract_hypertension_status
from src.prv.aggregation import PRV_FEATURE_COLUMNS, merge_prv_patient_features
from src.prv.pipeline import _atomic_write_dataframe, _atomic_write_text
from src.prv.segments import _as_bool
from src.pwa.analysis import PWA_FEATURE_COLUMNS, merge_pwa_patient_features
from src.quality.calibration import (
    ahi_group_labels, canonical_json, configuration_id, file_sha256, saved_policy_sample_mask,
)
from src.quality.controller import QualityController

STANDARD = {
    "hr_mean_median_eligible": ("HR", "mean", "median", "bpm"),
    "hr_mean_iqr_eligible": ("HR", "mean", "iqr", "bpm"),
    "acc_magnitude_std_median_eligible": ("ACC", "magnitude_std", "median", "1/64 g"),
    "acc_magnitude_std_iqr_eligible": ("ACC", "magnitude_std", "iqr", "1/64 g"),
    "eda_mean_median_eligible": ("EDA", "mean", "median", "µS"),
    "eda_std_median_eligible": ("EDA", "std", "median", "µS"),
    "temp_mean_median_eligible": ("TEMP", "mean", "median", "°C"),
    "temp_mean_iqr_eligible": ("TEMP", "mean", "iqr", "°C"),
    "bvp_std_median_eligible": ("BVP", "std", "median", "arbitrary"),
}
SIGNALS = tuple(sorted({item[0] for item in STANDARD.values()}))
WINDOW_COLUMNS = ["patient_id", "config_id", "signal", "window_id", "start_s", "end_s",
                  "stage", "status", "mean", "std", "magnitude_std"]
COMPARISONS = {">": operator.gt, ">=": operator.ge, "<": operator.lt, "<=": operator.le}


@dataclass(frozen=True)
class HighValueConfig:
    name: str
    signal: str
    metric: str
    quantile: float = 0.75
    cohort_aggregation: str = "median"
    comparison: str = ">"
    minimum_windows: int = 10

    def __post_init__(self):
        if (self.signal not in SIGNALS or not self.metric or not self.name
                or not 0 <= self.quantile <= 1 or type(self.minimum_windows) is not int
                or self.minimum_windows < 1 or self.comparison not in COMPARISONS
                or self.cohort_aggregation not in {"median", "mean"}):
            raise ValueError("Invalid high-value feature settings")


DEFAULT_HIGH_VALUES = (
    HighValueConfig("acc_high_activity_pct", "ACC", "magnitude_std"),
    HighValueConfig("hr_high_hr_pct", "HR", "mean"),
    HighValueConfig("eda_high_variability_pct", "EDA", "std"),
)


@dataclass(frozen=True)
class GenerationConfig:
    window_features: FeatureConfig = field(default_factory=lambda: FeatureConfig(statistics=("mean", "std")))
    high_values: tuple[HighValueConfig, ...] = DEFAULT_HIGH_VALUES
    ahi_thresholds: tuple[float, float, float] = (15, 5, 15)
    reuse_cache: bool = True
    regenerate_missing: bool = True


def json_read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def json_write(path: Path, payload) -> None:
    _atomic_write_text(path, canonical_json(payload) + "\n")


def read_table(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"patient_id": str, "participant_id": str},
                       float_precision="round_trip")


def eligible_windows(rows: pd.DataFrame) -> pd.DataFrame:
    """Filter on saved eligibility and actual stage composition, allowing eligible mixtures."""
    eligible = rows.loc[rows["stage_eligible"].map(_as_bool)]
    stages = eligible["stage_composition"].map(json.loads)
    return eligible.loc[stages.map(lambda composition: bool(composition)
                                   and set(composition) <= ELIGIBLE_STAGES).astype(bool)]


def ratio(numerator, denominator):
    return 100 * numerator / denominator if pd.notna(denominator) and denominator > 0 else np.nan


def continuous_sample_durations(timestamps, valid, rate):
    """Return observed valid-run durations without filling timestamp gaps."""
    times = timestamps[np.flatnonzero(valid)]
    if not len(times):
        return np.array([], dtype=float)
    runs = np.split(times, np.flatnonzero(np.diff(times) > 1.5 / rate) + 1)
    return np.array([run[-1] - run[0] + 1 / rate for run in runs])


def general_qc_summary(eligible, signal_name, segment_durations=None):
    rows = eligible.loc[eligible["signal"].eq(signal_name)]
    accepted = rows.loc[rows["signal_accepted"].map(_as_bool)]
    count = len(rows)
    passed = len(accepted)
    prefix = signal_name.lower() + "_general_qc_"
    values = {
        "eligible_windows": count, "accepted_windows": passed, "rejected_windows": count - passed,
        "accepted_pct": ratio(passed, count), "rejected_pct": ratio(count - passed, count),
        "eligible_duration_s": float((rows.end_s - rows.start_s).sum()),
        "accepted_duration_s": float((accepted.end_s - accepted.start_s).sum()),
        "valid_sample_duration_s": sum(segment_durations) if segment_durations is not None else np.nan,
        "continuous_segments": len(segment_durations) if segment_durations is not None else np.nan,
        "longest_segment_s": max(segment_durations, default=0) if segment_durations is not None else np.nan,
        "reason": None if count else "no_eligible_windows",
    }
    return {prefix + key: value for key, value in values.items()}


def _metric_groups(windows, signal, metric):
    selected = windows.loc[windows["signal"].eq(signal) & windows["status"].eq("extracted"),
                           ["patient_id", metric]]
    values = pd.to_numeric(selected[metric], errors="raise")
    finite = values.loc[np.isfinite(values)]
    return finite.groupby(selected.loc[finite.index, "patient_id"])


def high_value_feature(windows, ids, settings: HighValueConfig):
    """Estimate one threshold from equally weighted participant quantiles."""
    groups = _metric_groups(windows, settings.signal, settings.metric)
    counts = groups.size().reindex(ids, fill_value=0)
    quantiles = groups.quantile(settings.quantile).reindex(ids).where(counts.ge(settings.minimum_windows))
    qualified = quantiles.dropna()
    threshold = float(qualified.agg(settings.cohort_aggregation)) if len(qualified) else None
    values = pd.Series(np.nan, index=ids, name=settings.name)
    if threshold is not None:
        fractions = groups.apply(lambda group: 100 * COMPARISONS[settings.comparison](group, threshold).mean())
        values = fractions.reindex(ids).where(counts.ge(settings.minimum_windows)).rename(settings.name)
    return values, {
        **asdict(settings), "threshold": threshold, "contributing_participants": len(qualified),
        "patient_quantiles": {key: float(value) if pd.notna(value) else None
                              for key, value in quantiles.items()},
        "valid_window_counts": counts.to_dict(),
    }


def aggregate_windows(windows, ids, settings=DEFAULT_HIGH_VALUES):
    table = pd.DataFrame(index=pd.Index(ids, name="patient_id"))
    for name, (signal, metric, method, _) in STANDARD.items():
        groups = _metric_groups(windows, signal, metric)
        table[name] = groups.median() if method == "median" else groups.quantile(.75) - groups.quantile(.25)
    thresholds = {}
    for rule in settings:
        if rule.name in table:
            raise ValueError(f"Duplicate patient feature: {rule.name}")
        table[rule.name], thresholds[rule.name] = high_value_feature(windows, ids, rule)
    return table.reset_index(), thresholds


def extract_patient_windows(recording, patient_id, qc_rows, policy, feature_config):
    """Apply saved window decisions and replay their same-config sample mask."""
    accepted_eligible = eligible_windows(qc_rows)
    quality_settings = dict(policy["quality_config"])
    for key in ("enabled_checks", "exclusionary_checks"):
        quality_settings[key] = frozenset(quality_settings[key])
    if "exclusionary_checks_by_signal" in quality_settings:
        quality_settings["exclusionary_checks_by_signal"] = {
            name: frozenset(checks) for name, checks in quality_settings["exclusionary_checks_by_signal"].items()
        }
    quality = QualityConfig(**quality_settings)
    controller = FeatureExtractionController(feature_config)
    diagnostics = {"patient_id": patient_id}
    labels = recording.psg_labels
    diagnostics["eligible_stage_duration_s"] = sum(
        item.end - item.start for item in labels.intervals if item.stage in ELIGIBLE_STAGES
    )
    diagnostics["excluded_stage_duration_s"] = sum(
        item.end - item.start for item in labels.intervals if item.stage in {"P", "Missing"}
    )
    diagnostics["original_recording_duration_s"] = (
        labels.intervals[-1].end - labels.intervals[0].start if labels.intervals else np.nan
    )
    diagnostics["observed_recording_duration_s"] = sum(item.end - item.start for item in labels.intervals)
    rows = []
    available = set(recording.get_available_signals())
    signals = recording.get_signals(name for name in SIGNALS if name in available)
    for name in SIGNALS:
        if name not in signals:
            diagnostics.update(general_qc_summary(accepted_eligible, name))
            diagnostics[f"{name.lower()}_general_qc_reason"] = "signal_unavailable"
            continue
        signal = signals[name]
        matches = accepted_eligible.loc[accepted_eligible["signal"].eq(name)]
        accepted = matches.loc[matches["signal_accepted"].map(_as_bool)]
        used = np.zeros(signal.n_samples, dtype=bool)
        if not accepted.empty:
            checks = policy["active_rejection_checks"].get(
                name, policy["active_rejection_checks"].get("*", ())
            )
            required = quality.exclusionary_checks_for(name) | set(checks)
            registered = QualityController(config=quality).checks
            report = QualityController(
                checks=(check for check in registered if check.name in required), config=quality,
            ).run(signal)
            valid = saved_policy_sample_mask(signal, report, quality, checks, patient_id)
            bounds = np.searchsorted(signal.timestamps, accepted[["start_s", "end_s"]].to_numpy())
            for window, (left, right) in zip(accepted.itertuples(), bounds):
                feature_rows = controller.extract_signal(
                    signal.get_interval(window.start_s, window.end_s),
                    validity_mask=valid[left:right],
                )
                result, = feature_rows
                if result.status.value == "skipped":
                    raise ValueError(f"{name} feature extractor is unavailable: {result.reason}")
                used[left:right] = valid[left:right]
                rows.append({"patient_id": patient_id, "config_id": policy["config_id"], "signal": name,
                             "window_id": window.window_id, "start_s": window.start_s,
                             "end_s": window.end_s, "stage": window.stage,
                             "status": result.status.value, **result.features})
        durations = continuous_sample_durations(signal.timestamps, used, signal.storage_sampling_rate)
        diagnostics.update(general_qc_summary(accepted_eligible, name, durations))
    extra = list(dict.fromkeys([*WINDOW_COLUMNS, *feature_config.statistics,
                                *(f"magnitude_{metric}" for metric in feature_config.statistics)]))
    return pd.DataFrame(rows).reindex(columns=extra), diagnostics


def _checked_configuration(path):
    settings = json_read(path)
    content = {key: value for key, value in settings.items() if key != "config_id"}
    if settings["config_id"] != path.parent.name or configuration_id(content) != path.parent.name:
        raise ValueError(f"Configuration ID mismatch: {path}")
    return settings


def _load_qc_rows(path, policy, patient_id, provenance):
    manifest = json_read(path.with_suffix(".manifest.json"))
    if (manifest["config_id"] != policy["config_id"] or manifest["patient_id"] != patient_id
            or any(manifest[key] != provenance[key] for key in
                   ("source_sha256", "participant_info_sha256"))
            or manifest["configuration_sha256"] != provenance["qc_runtime_sha256"]):
        raise ValueError(f"Stale saved QC inputs for {patient_id}")
    rows = read_table(path)
    if (not rows["config_id"].eq(policy["config_id"]).all()
            or not rows["patient_id"].eq(patient_id).all()
            or rows.duplicated(["signal", "window_id"]).any()):
        raise ValueError(f"Unexpected saved QC rows: {path}")
    for _, signal_rows in rows.groupby("signal"):
        bounds = signal_rows.sort_values("start_s")[["start_s", "end_s"]].to_numpy(dtype=float)
        if (not np.isfinite(bounds).all() or (bounds[:, 1] <= bounds[:, 0]).any()
                or (bounds[1:, 0] < bounds[:-1, 1] - 1e-8).any()):
            raise ValueError(f"Invalid or overlapping QC window bounds: {path}")
    return rows


def _validate_patient_artifact(manifest, context, patient_id, prv_id):
    expected = {
        **{key: context[key] for key in (
            "source_sha256", "participant_info_sha256", "source_qc_windows_sha256",
            "source_qc_manifest_sha256", "source_qc_configuration_sha256", "source_qc_config_id",
        )},
        "participant_id": patient_id, "prv_config_id": prv_id,
    }
    if any(manifest.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Saved PRV/PWA inputs are stale for {patient_id}")


def prv_diagnostics(row, accepted_seconds, eligible_bvp_seconds):
    accepted = row["accepted_prv_windows"]
    eligible = row["eligible_prv_windows"]
    ppi = row["detected_ppi"]
    invalid, suspicious = row["invalid_ppi"], row["suspicious_ppi"]
    return {
        "prv_eligible_windows": eligible, "prv_accepted_windows": accepted,
        "prv_rejected_windows": row["rejected_prv_windows"],
        "prv_qc_accepted_pct": ratio(accepted, eligible),
        "prv_qc_rejected_pct": ratio(row["rejected_prv_windows"], eligible),
        "prv_detected_peaks": row["detected_peaks"], "prv_detected_ppi": ppi,
        "prv_valid_ppi": ppi - invalid - suspicious, "prv_invalid_ppi": invalid,
        "prv_suspicious_ppi": suspicious,
        "prv_invalid_ppi_pct": ratio(invalid, ppi), "prv_suspicious_ppi_pct": ratio(suspicious, ppi),
        "prv_accepted_duration_s": accepted_seconds,
        "prv_analyzable_coverage_pct": ratio(accepted_seconds, eligible_bvp_seconds),
        "prv_window_reason": None if eligible else "no_eligible_prv_windows",
        "prv_ppi_reason": None if ppi else "no_detected_ppi",
        "prv_coverage_reason": None if eligible_bvp_seconds > 0 else "no_eligible_bvp_duration",
    }


def pwa_diagnostics(row):
    pulses = row["detected_pulses"]
    eligible = row["eligible_bvp_duration_s"]
    coverage = row["analyzable_duration_s"]
    return {
        "pwa_evaluated_pulses": pulses, "pwa_valid_amplitudes": row["valid_amplitudes"],
        "pwa_invalid_amplitudes": row["invalid_amplitudes"],
        "pwa_valid_amplitude_pct": ratio(row["valid_amplitudes"], pulses),
        "pwa_invalid_amplitude_pct": ratio(row["invalid_amplitudes"], pulses),
        "pwa_eligible_bvp_duration_s": eligible, "pwa_analyzable_duration_s": coverage,
        "pwa_analyzable_coverage_pct": ratio(coverage, eligible),
        "pwa_detected_drops": row["detected_drops"], "pwa_status": row["status"],
        "pwa_amplitude_reason": None if pulses > 0 else "no_evaluated_pulses",
        "pwa_coverage_reason": None if eligible > 0 else "no_eligible_bvp_duration",
    }


def _definitions(config):
    definitions = {
        name: {"signal": signal, "window_metric": metric, "aggregation": method, "units": units,
               "qc_dependency": "signal-specific 30-second QC",
               "interpretation": f"{method.upper()} across eligible windows of {signal} {metric}"}
        for name, (signal, metric, method, units) in STANDARD.items()
    }
    for rule in config.high_values:
        definitions[rule.name] = {
            "signal": rule.signal, "window_metric": rule.metric, "aggregation": asdict(rule),
            "units": "%", "qc_dependency": "signal-specific 30-second QC",
            "interpretation": "Percentage of valid windows meeting the common cohort threshold",
        }
    for name in PRV_FEATURE_COLUMNS:
        definitions[name] = {"signal": "BVP", "window_metric": "RMSSD" if "rmssd" in name else "SDNN",
                             "aggregation": "median of accepted 300-second windows", "units": "ms",
                             "qc_dependency": "BVP and PPI QC", "interpretation": "Pulse rate variability"}
    for name, (method, units, meaning) in zip(PWA_FEATURE_COLUMNS, [
        ("event count / analyzable hours", "events/hour", "Frequency of sustained pulse amplitude reductions"),
        ("median of maximum event reductions", "%", "Typical drop depth"),
        ("median event duration", "s", "Typical time from first to last qualifying peak"),
    ]):
        definitions[name] = {"signal": "BVP", "window_metric": "raw peak minus trough and detected drop events",
                             "aggregation": method, "units": units, "qc_dependency": "BVP and amplitude QC",
                             "interpretation": meaning}
    return {name: {**item, "eligible_stages": sorted(ELIGIBLE_STAGES)}
            for name, item in definitions.items()}


def generate_patient_features(
    repository, *, qc_dir, prv_dir, pwa_dir, output_dir, cache_dir=None,
    patient_ids=None, config=GenerationConfig(), overwrite=False,
):
    """Export one row per requested participant and retain verifiable window caches."""
    qc_dir, prv_dir, pwa_dir, output_dir = map(Path, (qc_dir, prv_dir, pwa_dir, output_dir))
    cache_dir = Path(cache_dir) if cache_dir is not None else output_dir.parent / "window_cache"
    for destination in (output_dir, cache_dir):
        if any(destination.resolve().is_relative_to(Path(source).resolve()) for source in
               (qc_dir, prv_dir, pwa_dir, repository.config.dataset_dir, repository.recording_dir)):
            raise ValueError("Select output and cache directories outside source directories")
    filenames = ("patient_features.csv", "patient_qc_summary.csv", "feature_definitions.json",
                 "custom_thresholds.json", "generation_manifest.json")
    if not overwrite and any((output_dir / name).exists() for name in filenames):
        raise FileExistsError(f"Feature outputs already exist in {output_dir}")
    ids = tuple(repository.get_patient_ids() if patient_ids is None else patient_ids)
    if (not ids or len(ids) != len(set(ids)) or any(
        not isinstance(key, str) or not key or Path(key).name != key or key in {".", ".."} for key in ids
    )):
        raise ValueError("Participant IDs must be nonempty, unique identifiers")
    qc_path, prv_path, pwa_path = (qc_dir / "configuration.json", prv_dir / "config.json", pwa_dir / "config.json")
    qc, prv, pwa = map(_checked_configuration, (qc_path, prv_path, pwa_path))
    if (
        set(qc["included_stages"]) != ELIGIBLE_STAGES
        or not set(SIGNALS) <= set(qc["signals"])
        or any(qc["window_config"][key] != 30 for key in ("duration_seconds", "step_seconds"))
        or prv["prv_window"]["duration_seconds"] != 300
        or prv["source_bvp_qc_config_id"] != qc["config_id"]
        or pwa["source_bvp_qc_config_id"] != qc["config_id"]
        or pwa["source_prv_config_id"] != prv["config_id"]
        or pwa["source_bvp_qc_config_sha256"] != file_sha256(qc_path)
        or pwa["source_prv_config_sha256"] != file_sha256(prv_path)
    ):
        raise ValueError("Selected QC, PRV and PWA configurations are incompatible")
    extractor_settings = config.window_features
    if (not set(SIGNALS) <= extractor_settings.enabled_signals
            or not {"mean", "std"} <= set(extractor_settings.statistics)):
        raise ValueError("The patient feature matrix requires all five signals and mean/SD")
    window_metrics = {*extractor_settings.statistics,
                      *(f"magnitude_{metric}" for metric in extractor_settings.statistics)}
    if any(rule.metric not in window_metrics or
           (rule.metric.startswith("magnitude_") and rule.signal != "ACC") for rule in config.high_values):
        raise ValueError("A configured high-value metric is unavailable from the selected extractor")
    input_paths = [qc_path, prv_path, pwa_path, prv_dir / "patient_prv_features.csv",
                   prv_dir / "prv_qc_summary.csv", pwa_dir / "patient_pwa_features.csv",
                   pwa_dir / "pwa_qc_summary.csv", pwa_dir / "input_manifest.json"]
    prv_features, prv_summary, pwa_features, pwa_summary = [
        read_table(path) for path in input_paths[3:7]
    ]
    for table in (prv_features, prv_summary, pwa_features, pwa_summary):
        if table.patient_id.isna().any() or table.patient_id.duplicated().any():
            raise ValueError("Saved patient tables must have unique, nonmissing IDs")
    prv_summary = prv_summary.set_index("patient_id")
    pwa_summary = pwa_summary.set_index("patient_id")
    pwa_inputs = json_read(input_paths[-1])["patients"]
    data = repository.config
    info_path = Path(data.participant_info_path or Path(data.dataset_dir) / "participant_info.csv")
    metadata_hash = file_sha256(info_path)
    qc_identity = {key: value for key, value in qc.items() if key != "config_id"}
    runtime = {key: qc[key] for key in (
        "quality_config", "window_config", "active_rejection_checks", "included_stages", "signals",
        "binary_ahi_threshold", "ahi_lower_threshold", "ahi_upper_threshold",
    )}
    qc_runtime_hash = hashlib.sha256(canonical_json({
        "configuration": qc_identity, "runtime": runtime,
    }).encode()).hexdigest()
    feature_settings_id = configuration_id({
        "version": 1, "feature_config": asdict(extractor_settings), "storage_rate": data.storage_sampling_rate,
        "numpy": version("numpy"), "pandas": version("pandas"),
    })
    metadata, summaries, features, patient_inputs = [], [], [], {}
    prv_verified, pwa_verified = [], []
    for patient_id in ids:
        patient = repository.get_patient(patient_id)
        info = patient.info
        binary, lower, upper = config.ahi_thresholds
        a2, a3 = ahi_group_labels(info.ahi, binary_threshold=binary,
                                 lower_threshold=lower, upper_threshold=upper)
        metadata.append({"patient_id": patient_id, "ahi": info.ahi, "ahi_binary": a2,
                         "ahi_three_category": a3, "age": info.age, "sex": info.sex, "bmi": info.bmi,
                         "hypertension_status": extract_hypertension_status(info.medical_history)})
        source = Path(repository.recording_dir) / f"{patient_id}{data.recording_suffix}"
        qc_csv = qc_dir / "windows" / f"{patient_id}.csv"
        if not qc_csv.is_file() or not qc_csv.with_suffix(".manifest.json").is_file():
            summaries.append({"patient_id": patient_id, "general_qc_reason": "missing_final_qc",
                              "prv_input_reason": "missing_final_qc", "pwa_input_reason": "missing_final_qc"})
            continue
        context = {
            "source_sha256": file_sha256(source), "participant_info_sha256": metadata_hash,
            "qc_runtime_sha256": qc_runtime_hash, "source_qc_config_id": qc["config_id"],
            "source_qc_configuration_sha256": file_sha256(qc_path),
            "source_qc_windows_sha256": file_sha256(qc_csv),
            "source_qc_manifest_sha256": file_sha256(qc_csv.with_suffix(".manifest.json")),
        }
        qc_rows = _load_qc_rows(qc_csv, qc, patient_id, context)
        qc_eligible = eligible_windows(qc_rows)
        eligible_bvp = general_qc_summary(qc_eligible, "BVP")["bvp_general_qc_eligible_duration_s"]
        diag = {"patient_id": patient_id}
        for name in SIGNALS:
            diag.update(general_qc_summary(qc_eligible, name))
        cache = cache_dir / qc["config_id"] / feature_settings_id / patient_id
        cache_csv, cache_manifest = cache / "windows.csv", cache / "manifest.json"
        identity = {**context, "feature_settings_id": feature_settings_id}
        cached = json_read(cache_manifest) if config.reuse_cache and cache_manifest.is_file() else {}
        if (cached.get("inputs") == identity and cache_csv.is_file()
                and cached.get("windows_sha256") == file_sha256(cache_csv)):
            rows = read_table(cache_csv)
            diag.update(cached["diagnostics"])
        elif config.regenerate_missing:
            rows, measured = extract_patient_windows(patient.recording, patient_id, qc_rows, qc, extractor_settings)
            diag.update(measured)
            _atomic_write_dataframe(cache_csv, rows)
            json_write(cache_manifest, {"inputs": identity, "windows_sha256": file_sha256(cache_csv),
                                        "diagnostics": {key: value if pd.notna(value) else None
                                                        for key, value in measured.items()}})
        else:
            rows = pd.DataFrame(columns=WINDOW_COLUMNS)
            diag["general_qc_reason"] = "feature_cache_unavailable"
        if not rows.empty:
            features.append(rows)
        prv_manifest = prv_dir / "manifests" / f"{patient_id}.json"
        prv_windows = prv_dir / "windows" / f"{patient_id}.csv"
        if patient_id in prv_summary.index and prv_manifest.is_file() and prv_windows.is_file():
            saved = json_read(prv_manifest)
            _validate_patient_artifact(saved, context, patient_id, prv["config_id"])
            if saved["output_sha256"]["windows"] != file_sha256(prv_windows):
                raise ValueError(f"Corrupt PRV windows for {patient_id}")
            windows = read_table(prv_windows)
            mask = windows["window_accepted"].map(_as_bool).astype(bool)
            if not windows["participant_id"].eq(patient_id).all() or windows["window_id"].duplicated().any():
                raise ValueError(f"Invalid PRV windows for {patient_id}")
            if int(mask.sum()) != prv_summary.loc[patient_id, "accepted_prv_windows"]:
                raise ValueError(f"PRV summary disagrees with validated windows for {patient_id}")
            diag.update(prv_diagnostics(prv_summary.loc[patient_id], windows.loc[mask, "duration_s"].sum(),
                                        eligible_bvp))
            prv_verified.append(patient_id)
            context["prv_manifest_sha256"] = file_sha256(prv_manifest)
        else:
            diag["prv_input_reason"] = "missing_saved_prv"
        if patient_id in pwa_inputs and "final" in pwa_inputs[patient_id]["completed_configurations"] and patient_id in pwa_summary.index:
            _validate_patient_artifact(pwa_inputs[patient_id], context, patient_id, prv["config_id"])
            diag.update(pwa_diagnostics(pwa_summary.loc[patient_id]))
            pwa_verified.append(patient_id)
        else:
            diag["pwa_input_reason"] = "missing_or_failed_saved_pwa"
        summaries.append(diag)
        patient_inputs[patient_id] = {**context, "window_cache": str(cache_csv) if not rows.empty else None}
    windows = (pd.concat(features, ignore_index=True) if features else
               pd.DataFrame(columns=list(dict.fromkeys([*WINDOW_COLUMNS, *sorted(window_metrics)]))))
    patient_standard, thresholds = aggregate_windows(windows, ids, config.high_values)
    matrix = pd.DataFrame(metadata).merge(patient_standard, on="patient_id", validate="one_to_one")
    matrix = merge_prv_patient_features(matrix, prv_features.loc[prv_features.patient_id.isin(prv_verified)])
    matrix = merge_pwa_patient_features(matrix, pwa_features.loc[pwa_features.patient_id.isin(pwa_verified)])
    empty_qc = pd.DataFrame(columns=["signal", "signal_accepted", "start_s", "end_s"])
    general_fields = {key: value for name in SIGNALS
                      for key, value in general_qc_summary(empty_qc, name).items()}
    prv_fields = prv_diagnostics(dict.fromkeys(prv_summary.columns, 0), 0, 0)
    pwa_fields = pwa_diagnostics(dict.fromkeys(pwa_summary.columns, 0))
    diagnostics = pd.DataFrame(summaries).reindex(columns=[
        "patient_id", "original_recording_duration_s", "observed_recording_duration_s",
        "eligible_stage_duration_s", "excluded_stage_duration_s", "general_qc_reason",
        *general_fields, "prv_input_reason", *prv_fields, "pwa_input_reason", *pwa_fields,
    ])
    cohort = {"selection": "all_available" if patient_ids is None else "explicit_ids",
              "patient_ids": ids, "eligible_stages": sorted(ELIGIBLE_STAGES)}
    _atomic_write_dataframe(output_dir / filenames[0], matrix)
    _atomic_write_dataframe(output_dir / filenames[1], diagnostics)
    json_write(output_dir / filenames[2], _definitions(config))
    json_write(output_dir / filenames[3], {"cohort": cohort, "features": thresholds,
                                           "window_feature_config_id": feature_settings_id,
                                           "qc_config_id": qc["config_id"]})
    json_write(output_dir / filenames[4], {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(), "cohort": cohort,
        "qc_config_id": qc["config_id"], "prv_config_id": prv["config_id"], "pwa_config_id": pwa["config_id"],
        "settings": asdict(config), "window_feature_config_id": feature_settings_id,
        "inputs": {str(path): file_sha256(path) for path in [*input_paths, info_path]},
        "patient_inputs": patient_inputs,
        "outputs": {name: file_sha256(output_dir / name) for name in filenames[:-1]},
        "software": {name: version(name) for name in ("numpy", "pandas", "neurokit2")},
    })
    return matrix, diagnostics
