# DREAMT Phases A, B, and C architecture

`PatientRepository` reads participant metadata, discovers matching local CSVs, and constructs a `Patient` from `PatientInfo` and `NightRecording`. `PatientInfo` retains continuous AHI and OAHI separately, supports configurable AHI thresholds, and preserves additional source columns. Missing clinical numbers are represented as `None`. History remains source text, and callers can supply their own interpretation rule.

`NightRecording` inspects the header during construction. Signal access reads the timestamp and requested columns in chunks. An interval query retains rows in the half-open range `[start, end)` and parses timestamps with float64 precision. `get_signals` batches channels into one scan. The loader checks timestamp order within and across chunks. CSV interval queries still scan the file, so I/O scales with file size. PSG labels and respiratory sample flags are loaded only when requested, cached on that recording, and cleared by `release()`; physiological signal arrays are not cached.

The signal subclasses share the `BaseSignal` interface. ACC stores X, Y, and Z together in that order. The duration property reports elapsed time between the first and last retained timestamps. The number of samples counts stored rows, including missing and repeated values. The original sensor rate and storage grid rate are separate. CSV-loaded IBI has a `grid_aligned` representation. Only externally validated beat sequences should be constructed with `storage_sampling_rate=None`. Repeated HR and IBI rows do not establish independent observations.

`PSGLabels` retains source timestamps and labels and exposes stage intervals. Blank annotations and the explicit `Missing` label both represent unknown coverage in interval queries. Gaps in the annotation grid remain gaps. The default stage exclusion is `P` and `Missing`; `W`, R and N1/N2/N3 remain eligible. Window-stage queries use separate unknown-stage and transition policies. Epoch bounds and membership use a participant-specific `epoch_origin_seconds`, independent of label transitions; consecutive epochs with the same label remain distinct. When a constant origin is insufficient, supply known epoch intervals with `PSGLabels.from_epoch_intervals` and optionally pass that object to `PatientRepository.get_patient(..., psg_labels=labels)`. The repository does not infer or correct offsets. Respiratory flags remain sample-level annotations, not detected events.

## Signal quality control

`src.quality` runs independent checks on already-loaded `BaseSignal` objects. `QualityController.run()` evaluates one signal, `run_many()` evaluates only supplied signals, and `run_recording()` delegates selected channels and optional intervals to `NightRecording.get_signals()`. The controller does not load other channels or modify samples. Reports preserve individual results, masks, flagged intervals, parameters, and signal-rate metadata; `reports_to_dataframe()` creates a tabular summary.

`QualityConfig` selects enabled checks, identifies exclusionary checks, and accepts per-check/per-signal parameters. Missing values and timestamp integrity are enabled and exclusionary for every signal by default. Flatline, abrupt-change, and range checks are skipped unless configured for a signal in `check_parameters` or explicitly enabled globally. A configured check is diagnostic unless selected through `exclusionary_checks_by_signal` for that signal. A globally exclusionary additional check must also be enabled/evaluated for every signal; otherwise, the combined mask is unavailable where a selected check was skipped. A combined validity mask returns `None` when a selected exclusionary check was skipped or otherwise has no usable mask, rather than treating unevaluated samples as valid. Timestamp gap checks use the stored-grid rate and can accept `segment_start_indices` to distinguish intentional concatenated intervals. Flatline analysis samples at the signal's original rate to avoid treating 64 Hz resampling repeats as independent observations. Grid-aligned IBI is skipped by flatline analysis by default and its representation remains in report metadata.

Example:

```python
from src.config import QualityConfig
from src.io.patient_repository import PatientRepository
from src.quality import QualityController

repository = PatientRepository()
recording = repository.get_patient("S002").recording
signal = recording.get_signal_interval("EDA", 1000, 1300)
qc = QualityController(
    config=QualityConfig(
        check_parameters={
            "flatline": {"EDA": {"window_seconds": 30, "min_variation": 0.0}},
        },
        exclusionary_checks_by_signal={"EDA": frozenset({"flatline"})},
    ),
)
report = qc.run(signal)
summary = report.to_dataframe()
valid_samples = report.combined_validity_mask()
```

No physiological range limits are supplied by default. Flatline variation, abrupt-change thresholds, and any signal ranges should be configured for the intended analysis and reviewed against DREAMT recordings before exclusionary use.

## Preprocessing and windows

`SignalPreprocessor` returns a `ProcessedSignal` that references the original signal and carries separate masks for original missing values, invalid values, QC exclusions, interval selection, and stage selection. `masked_values()` creates a new NaN-masked copy only when requested. The source values and timestamps are not rewritten. Stage selection uses `PSGLabels` and keeps the original time axis, so disjoint selected stages remain separate.

`WindowGenerator` creates half-open windows from actual timestamps. A `WindowConfig` defines duration, step or overlap, optional time bounds, minimum grid-row coverage, allowed stages, stage-assignment policy, majority threshold, and the incomplete-window policy. It uses the configured PSG epoch origin when assigning stages, otherwise it uses the PSG model's explicit annotation intervals. Multi-signal windows share time boundaries but report validity and coverage per signal. Data are exposed as zero-copy contiguous segments; gaps or disjoint selections are not joined into a synthetic continuous series. Grid-row and independent-observation counts are reported separately. Grid-aligned IBI has no inferred independent-observation count.

Example workflow:

```python
from src.config import PreprocessingConfig, WindowConfig
from src.io.patient_repository import PatientRepository
from src.processing import SignalPreprocessor, WindowGenerator, windows_to_dataframe
from src.quality import QualityController

recording = PatientRepository().get_patient("S002").recording
signals = recording.get_signals(["BVP", "EDA"], interval=(1000, 4000))
qc = QualityController()
qc_reports = {name: qc.run(signal) for name, signal in signals.items()}

stages = frozenset({"N1", "N2", "N3", "R"})
preprocessor = SignalPreprocessor(PreprocessingConfig(selected_stages=stages))
processed = {
    name: preprocessor.process(
        signal, qc_report=qc_reports[name], psg_labels=recording.psg_labels
    )
    for name, signal in signals.items()
}
window_config = WindowConfig(
    duration_seconds=60,
    overlap_seconds=30,
    minimum_valid_coverage=0.8,
    stage_assignment_policy="majority_stage",
    allowed_stages=stages,
    minimum_majority_coverage=0.8,
    incomplete_policy="reject",
)
windows = WindowGenerator(window_config).generate_many(
    processed,
    psg_labels=recording.psg_labels,
    patient_id="S002",
    recording_id=recording.recording_id,
)
summary = windows_to_dataframe(windows)
```

`PreprocessingConfig.enabled_operations` controls QC masking, interval selection, and stage selection. `exclusionary_checks` can override the policy carried by a QC report; diagnostic-only results do not mask samples. `WindowConfig.minimum_valid_coverage` defaults to `None`, so a project must choose a threshold before requiring one. With `incomplete_policy="reject"` windows crossing a signal gap or ending with a partial duration are rejected. `"include"` retains them with separate segments and an explicit incomplete status. No preprocessing filtering, interpolation, resampling, or feature extraction is performed.

## Feature extraction and aggregation

`src.features` implements scalar `StatisticalFeatureExtractor` support for BVP, HR, EDA, and TEMP, plus `ACCFeatureExtractor` for synchronized X/Y/Z axes and raw magnitude. Extractors return `FeatureResult` objects with status, stored-grid counts, valid-grid rows, selected independent observations, coverage, settings, and numeric features. Standard deviation and variance use the configured `ddof` (population convention, `ddof=0`, by default) and are NaN with fewer than two observations. Other statistics are NaN when the configured minimum observation or coverage requirement is not met.

The default resampling policy selects representative rows according to original sampling-rate metadata, restarting at recording gaps. It never uses value changes or `drop_duplicates()` to infer observations. Thus HR/EDA/TEMP/ACC statistics do not give repeated 64 Hz grid values extra weight. This cadence-based sampling cannot reconstruct the exact sensor sample phase or original sample values if that sequence was not retained; `resampling_policy="stored_grid"` is available when grid-row summaries are explicitly intended. Grid-aligned IBI is disabled by default and is skipped for both descriptive IBI and HRV requests. Descriptive statistics can be enabled for an externally validated beat-interval representation, but are named as stored-representation descriptions, not HRV.

`FeatureExtractionController` accepts `BaseSignal` or Phase C `ProcessedSignal`, and can extract accepted `AnalysisWindow`s or a selected collection of continuous segments. A window is skipped if it or its signal is rejected, unless `FeatureConfig.include_rejected_windows=True`. Validity masks come from Phase C; diagnostic-only QC flags remain diagnostic. Segment-level output is limited to distributional features, so it never computes temporal differences across gaps. ACC magnitude is `sqrt(X² + Y² + Z²)` from shared rows; it includes gravity and is not a dynamic-activity measure.

`FeatureAggregator.aggregate_recording()` creates segment-, window-, stage-, and patient-level pandas DataFrames. Segment features pool valid observations from the selected contiguous segments without calculating temporal differences across gaps. Stage and patient statistics are calculated directly from selected source observations with each independent observation counted once, not by averaging window statistics. Consequently overlapping windows do not bias whole-sleep or stage summaries. Original PSG stage rows (`R`, `N1`, `N2`, `N3`) remain distinct from configurable `REM`, `NREM`, and `sleep` groups. Patient columns follow `{signal}_{feature}_{stage}`, such as `HR_mean_sleep`, `HR_std_rem`, `EDA_median_nrem`, and `ACC_magnitude_mean_rem`. The patient table also includes per-signal and stage-group candidate/valid independent-observation counts, valid coverage fractions, and nominal valid analyzed duration where a sampling rate is known. Duration is valid observation count divided by the effective observation rate; it is not elapsed wall-clock span and does not bridge gaps. Missing stages or signals remain NaN with a reason; the patient row is retained.

`FeatureConfig` selects signal types, extractors, statistics, sampling policy, `ddof`, minimum valid observations/coverage, stage groups, rejected-window behavior, output levels (`window`, `segment`, `stage`, `patient`), and the column-name template. The conservative defaults enable BVP/HR/EDA/TEMP/ACC and statistical/ACC extractors, exclude IBI, and impose no minimum coverage threshold. `FeatureTables.export_csv()` exports all four tables and refuses to overwrite existing files unless `overwrite=True`; settings and processing/QC-mask history are retained in the tables.

## BVP-derived PRV

`src.prv` is a separate BVP pulse-rate-variability path. It reads saved final-QC results for accepted, stage-eligible, non-overlapping 30-second BVP windows and validates their source and participant-metadata manifests. It does not rerun or modify QC. Only adjacent accepted windows are joined; non-finite samples and timestamp gaps split segments. Peak detection uses NeuroKit2 at the BVP sampling rate, with artifact correction disabled by default.

Pulse-to-pulse intervals receive separately configurable absolute-range and neighboring-relative-change checks. Suspicious intervals remain flagged. By default, suspicious PPIs may contribute to SDNN but not RMSSD differences involving them; invalid intervals are excluded, and a configurable flagged-interval fraction can reject a PRV window. Features are calculated only for complete, non-overlapping 300-second windows. Short tails and rejected windows remain diagnostic. Patient outputs are medians across accepted windows, with no extreme-patient exclusion. These BVP-derived PRV summaries are not ECG-derived HRV, do not use grid-aligned IBI, and are limited by the 64 Hz BVP timing resolution. Thresholds require calibration and are not clinical standards.

For windows, `WindowConfig.allowed_stages=None` applies `PSGConfig.excluded_stages` (P and Missing are excluded by default; W, R and N1/N2/N3 remain eligible). Supplying `allowed_stages` explicitly overrides that exclusion set. `Missing` remains governed by `PSGConfig.unknown_stage_policy`: rejected by default, or assigned as `Missing` when that policy is `allow`; it is never counted as a known sleep stage. This applies to both configured-origin epochs and explicit annotation intervals.

Runnable synthetic workflow (writes only to a temporary directory):

```shell
python -m examples.phase_d_synthetic
```

The example loads one synthetic patient through `PatientRepository`, requests only BVP/HR/EDA/TEMP/ACC, applies missing-value/timestamp QC, selects N1/N2/N3/R, creates 60-second windows at 50% overlap, extracts statistical and ACC-magnitude features, and aggregates REM/NREM/whole-sleep results. It does not use IBI-derived HRV.

## Local schema

The checked recording sample used a 0.015625-second step, consistent with 64 Hz. The local metadata table uses `AGE` and `GENDER`. The repository also accepts `Age` and `GEDNER`. Local recordings expose `Multiple_Events`. The loader preserves that name and loads `Mixed_Apnea` separately when present. The 100 Hz files and the derived sleep-only CSVs are outside the default input path. Use `DataConfig` to override paths, filename suffix, chunk size, storage rate, and known epoch origins.

## Example

Run from the repository root with NumPy and pandas installed.

```python
from src.config import PSGConfig
from src.io.patient_repository import PatientRepository

repository = PatientRepository(psg_config=PSGConfig(excluded_stages={"P", "W"}))
patient = repository.get_patient(repository.get_patient_ids()[0])
recording = patient.recording
eda = recording.get_signal_interval("EDA", 1000, 1030)
batch = recording.get_signals(["ACC", "HR"], interval=(1000, 1030))
annotations = recording.psg_labels.get_stages(1000, 1030)
```

`get_stages` returns source annotation coverage. Use `recording.get_stage_intervals("NREM")` for intervals selected with the recording's configured stage exclusions.

Install the declared development dependencies with `python -m pip install -r requirements-dev.txt`, then run `python -m pytest -q` from the repository root. Tests create CSV fixtures in temporary directories.
