# DREAMT pipeline architecture and configuration

This document explains the implemented Phases A-D pipeline. It describes the actual public classes in `src/`; it does not describe proposed or future APIs.

## 1. End-to-end flow

For one participant, the pipeline is:

```text
DataConfig
  -> PatientRepository
     -> PatientInfo + NightRecording
        -> CSVRecordingLoader
           -> lazy PSGLabels and/or BaseSignal
              -> QualityController
                 -> QualityReport
                    -> SignalPreprocessor
                       -> ProcessedSignal
                          -> WindowGenerator
                             -> AnalysisWindow
                                -> FeatureExtractionController
                                   -> window/segment/stage features
                                      -> FeatureAggregator
                                         -> window/stage/patient tables
```

Example:

```python
repository = PatientRepository()
patient = repository.get_patient("SID")
recording = patient.recording

raw = recording.get_signals(
    ("BVP", "EDA"),
    interval=(1000.0, 4000.0),
)
qc_reports = {
    name: QualityController().run(signal)
    for name, signal in raw.items()
}
processed = {
    name: SignalPreprocessor(
        PreprocessingConfig(selected_stages=frozenset({"N1", "N2", "N3", "R"}))
    ).process(
        signal,
        qc_report=qc_reports[name],
        psg_labels=recording.psg_labels,
    )
    for name, signal in raw.items()
}
windows = WindowGenerator(
    WindowConfig(
        duration_seconds=60,
        step_seconds=30,
        allowed_stages=frozenset({"N1", "N2", "N3", "R"}),
    )
).generate_many(
    processed,
    psg_labels=recording.psg_labels,
    patient_id=patient.info.patient_id,
    recording_id=recording.recording_id,
)
tables = FeatureAggregator(FeatureConfig(
    enabled_signals=frozenset({"BVP", "EDA"}),
    enabled_extractors=frozenset({"statistical"}),
)).aggregate_recording(
    processed,
    patient_id=patient.info.patient_id,
    recording_id=recording.recording_id,
    psg_labels=recording.psg_labels,
    windows=windows,
)
```

The source arrays are not rewritten. QC and preprocessing communicate through masks and metadata.

## 2. Configuration classes

### `DataConfig`

Defined in `src/config.py`.

| Parameter | Default | Purpose |
|---|---:|---|
| `dataset_dir` | `Path("data")` | Root path used for the participant file and recording directory |
| `participant_info_path` | `None` | Override for participant metadata; otherwise `<dataset_dir>/participant_info.csv` |
| `recording_dir` | `None` | Override for recordings; otherwise `<dataset_dir>/data_64Hz` |
| `recording_suffix` | `_whole_df.csv` | Participant recording filename suffix |
| `chunk_size` | `100000` | CSV rows read per chunk |
| `storage_sampling_rate` | `64.0` | Common DREAMT grid sampling rate |
| `epoch_origins` | `{}` | Participant-to-epoch-origin mapping; no offsets are inferred |

It changes data access and timestamp interpretation, but not the values stored in the CSV.

### `AHIClassificationConfig`

| Parameter | Default | Purpose |
|---|---:|---|
| `moderate_threshold` | `5.0` | Lower boundary for the moderate category |
| `high_threshold` | `15.0` | Lower boundary for the high category |

`PatientInfo.classify_ahi()` returns `low`, `moderate`, `high`, or `None`. The exact thresholds should remain explicit in an experiment.

### `PSGConfig`

| Parameter | Default | Valid values or type | Purpose |
|---|---:|---|---|
| `excluded_stages` | `{"P", "Missing"}` | subset of P/W/N1/N2/N3/R/Missing | Default PSG stages excluded |
| `unknown_stage_policy` | `reject_for_stage_analysis` | `reject_for_stage_analysis`, `allow` | Missing/unknown label behavior |
| `transition_policy` | `reject` | `reject`, `majority_stage`, `allow_mixed` | Policy for explicit PSG helper methods |
| `epoch_duration_seconds` | `30.0` | positive finite number | Epoch duration |
| `epoch_origin_seconds` | `None` | finite number or `None` | Known constant epoch origin |
| `stage_groups` | `{"REM":{"R"},"NREM":{"N1","N2","N3"},"sleep":{"N1","N2","N3","R"},"eligible":{"W","R","N1","N2","N3"}}` | mapping of names to subsets | Named stage groups |

The default excludes P and Missing but retains W, N1, N2, N3 and R. Missing is not a known sleep stage unless `unknown_stage_policy="allow"` is explicitly used. When `epoch_origin_seconds` is `None`, a window needs explicit or source annotation intervals.

### `QualityConfig`

| Parameter | Default | Valid values or type | Purpose |
|---|---:|---|---|
| `enabled_checks` | missing, timestamp | set of implemented check names | Checks explicitly enabled globally for all signals |
| `exclusionary_checks` | missing, timestamp | subset of selected check names | Which results contribute to `combined_validity_mask()` |
| `check_parameters` | `{}` | check -> wildcard/signal -> parameter mapping | Per-signal threshold overrides; a configured check is enabled for matching signals |
| `exclusionary_checks_by_signal` | `{}` | signal -> set of check names | Additional exclusions for only the named signal(s); `*` applies to all |

The default enabled and exclusionary checks are `missing_values` and `timestamp_integrity`. An entry in `check_parameters` enables that check only for the named signal, or all signals if the key is `*`. Listing an additional check in `enabled_checks` remains an explicit global opt-in. Extra checks are diagnostic unless included in `exclusionary_checks_by_signal` for that signal. A global exclusionary check must also be enabled and evaluated for every signal.

No BVP/EDA range values are configured by default.

### `PreprocessingConfig`

| Parameter | Default | Valid values or type | Purpose |
|---|---:|---|---|
| `enabled_operations` | QC, interval, stage | subset of three operations | Mask and selection operations |
| `exclusionary_checks` | `None` | set or `None` | Override QC report policy |
| `selected_stages` | `None` | subset of PSG STAGES | Sleep stages to retain |
| `start_seconds` | `None` | finite number or `None` | Optional interval start |
| `end_seconds` | `None` | finite number or `None` | Optional interval end |

`None` `exclusionary_checks` means use the policy from `QualityReport`.

### `WindowConfig`

| Parameter | Default | Valid values or type | Purpose |
|---|---:|---|---|
| `duration_seconds` | required | positive finite number | Window length |
| `step_seconds` | `None`, resolved to duration | positive finite number or `None` | Start-to-start spacing |
| `overlap_seconds` | `None` | >=0 and < duration | Alternative way to define step |
| `start_seconds` | `None` | finite number or `None` | Window-generation start |
| `end_seconds` | `None` | finite number or `None` | Window-generation end |
| `minimum_valid_coverage` | `None` | 0-1 or `None` | Grid-row rejection threshold |
| `stage_assignment_policy` | `single_stage` | `single_stage`, `majority_stage`, `mixed_stage` | Assign stage to each window |
| `allowed_stages` | `None` | subset of PSG STAGES or `None` | Eligible window stages |
| `minimum_majority_coverage` | `0.5` | (0,1] | Majority fraction |
| `incomplete_policy` | `reject` | `reject`, `include` | Handle gaps and partial windows |
| `boundary_tolerance_seconds` | `1e-9` | >=0 | Timestamp tolerance |

It is invalid to set both `step_seconds` and `overlap_seconds`.

### `FeatureConfig`

| Parameter | Default | Valid values or type | Purpose |
|---|---:|---|---|
| `enabled_signals` | BVP,HR,EDA,TEMP,ACC | set subset of BVP/HR/EDA/TEMP/ACC/IBI | Signals considered |
| `enabled_extractors` | statistical,acc | supported extractor names | Extractor classes run |
| `statistics` | mean, median, std, variance,min,max,q25,q75,iqr | supported names | Scalar statistics |
| `ddof` | `0` | >=0 integer | Variance/std degrees of freedom |
| `resampling_policy` | `independent_observations` | independent_observations, stored_grid | Lower-rate observation weighting |
| `minimum_valid_observations` | `1` | >=1 integer | Minimum valid representative observations |
| `minimum_valid_coverage` | `None` | 0-1 or `None` | Minimum valid fraction |
| `include_rejected_windows` | `False` | boolean | Extract rejected windows when explicitly requested |
| `output_levels` | window,segment,stage,patient | subset of four names | Tables to produce |
| `stage_groups` | REM/NREM/sleep | mapping to R and N1-N3 | Stage aggregation |
| `feature_name_template` | `{signal}_{feature}_{stage}` | containing all three fields | Patient and wide-column naming |

## 3. Important classes

### `CSVRecordingLoader`

**Responsibility:** read a DREAMT CSV lazily in chunks, validate the header and timestamp order, and select a half-open interval `[start, end)`.

**Constructor:** `path`, `chunk_size`.

**Public properties/methods:** `path`, `columns`, `read_columns()`.

**Receives:** CSV column names, optional interval, optional text-column names.

**Returns:** pandas `DataFrame`.

**Interactions:** used by `NightRecording`; validates against `BaseSignal` timestamp rules.

**Storage:** one CSV stream and chunk-local data only; does not cache all rows.

### `PatientRepository`

**Responsibility:** read participant metadata, discover participant IDs with matching recordings, apply local epoch origins, and construct `Patient` objects.

**Constructor:** `DataConfig`, `PSGConfig`.

**Methods:** `get_patient_ids()`, `get_patient(patient_id, psg_labels=None)`.

**Returns:** patient ID tuples and `Patient` objects.

**Interactions:** `PatientInfo`, `NightRecording`, `CSVRecordingLoader`, `PSGLabels`.

**Storage:** metadata dictionary and configuration, while signal arrays remain lazy.

### `PatientInfo`

**Responsibility:** hold clinical metadata and classify AHI.

**Constructor fields:** patient ID, age, sex, BMI, AHI, OAHI, medical history, sleep disorders, additional metadata.

**Public methods:** `classify_ahi()`, `history_indicator()`.

Missing numeric values are `None`; source-history text is not interpreted automatically.

### `Patient`

A small pair of `PatientInfo` and `NightRecording`. It validates matching patient and recording IDs.

### `NightRecording`

**Responsibility:** inspect available recording columns, lazily load selected signals and PSG annotations, and batch channel reads.

**Constructor:** recording and patient IDs, `CSVRecordingLoader`, storage rate, PSG config/labels, metadata.

**Methods:** `get_available_signals()`, `get_signal()`, `get_signal_interval()`, `get_signals()`, PSG and respiratory annotation properties.

**Returns:** one or more `BaseSignal` objects and `PSGLabels`.

**Interactions:** `CSVRecordingLoader`, signal subclasses, `PSGLabels`, `PatientRepository`.

**Storage:** caches PSG and respiratory annotations; it does not cache all wearable arrays.

### `BaseSignal` and signal subclasses

**Responsibility:** retain timestamps and numeric values on the original loaded time axis.

**Base constructor:** timestamps, values, storage sampling rate, signal ID, processing history, metadata.

**Properties:** `n_samples`, `duration`, `timestamps`, `values`, `processing_history`, `metadata`.

**Methods:** `get_interval()`, `copy()`.

Subclasses:

- `BVPSignal`: 64 Hz, arbitrary units
- `EDASignal`: 4 Hz, µS
- `TemperatureSignal`: 4 Hz, °C
- `HRSignal`: 1 Hz, bpm
- `ACCSignal`: 32 Hz, three synchronized axes, `1/64 g`
- `IBISignal`: grid-aligned by default or externally validated beat intervals when constructed with no storage sampling rate

`n_samples` counts stored rows, not independent physiological observations.

### `StageInterval`, `EventAnnotation`, `PSGLabels`

**Responsibility:** represent and query source PSG coverage and sample-level respiratory flags.

`StageInterval` has start/end/stage. `PSGLabels` supports source interval queries, epoch bounds, stage assignment, and explicit epoch intervals.

Important methods: `get_stages()`, `get_stage()`, `get_stage_for_window()`, `get_valid_intervals()`, `get_stage_intervals()`, `epoch_bounds()`, `get_epoch_stage()`.

`get_stages()` includes Missing intervals and clips source coverage to the query.

### `QualityCheck`, individual QC checks

**Responsibility:** evaluate one loaded signal and return a structured result without modifying it.

Implemented checks:

- `MissingValueCheck`
- `TimestampIntegrityCheck`
- `FlatlineCheck`
- `AbruptChangeCheck`
- `RangeCheck`

Individual constructors and parameters are documented in the QC section below.

### `QualityController`

**Responsibility:** run configured checks on a signal or selected recording channels.

**Constructor:** optional custom check instances and `QualityConfig`.

**Methods:** `run()`, `run_many()`, `run_recording()`.

**Returns:** `QualityReport` objects. It does not load all channels unless they are explicitly requested.

### `QualityCheckResult` and `QualityReport`

`QualityCheckResult` stores status, counts, percentage, flagged and validity masks, intervals, metrics, parameters, and reason.

`QualityReport` stores all results and the exclusionary check names. `combined_validity_mask()` intersects exclusionary validity masks. It returns `None` if an exclusionary check was skipped or has no usable mask.

### `SignalPreprocessor`

**Responsibility:** combine non-destructive QC, interval, and PSG-stage masks around an original signal.

**Constructor:** `PreprocessingConfig`.

**Method:** `process(signal, qc_report=None, qc_mask=None, psg_labels=None)`.

It returns `ProcessedSignal`; it never changes source values or timestamps.

### `ProcessedSignal`

Stores references and masks:

- `original_missing_mask`
- `original_invalid_mask`
- `qc_validity_mask`
- `interval_mask`
- `stage_mask`
- `validity_mask`

`selection_mask` is interval plus stage selection. `masked_values()` creates a non-mutating float copy with invalid rows set to NaN.

### `WindowGenerator`

**Responsibility:** create common time windows and attach signal-specific coverage and valid/independent row counts.

**Constructor:** `WindowConfig`.

**Methods:** `generate()`, `generate_many()`.

**Returns:** `AnalysisWindow` tuples. `windows_to_dataframe()` converts summaries to a table.

The generator splits disjoint valid portions into `WindowDataSegment`s. It does not concatenate across gaps.

### `FeatureInput`, `BaseFeatureExtractor`

`FeatureInput` is a non-mutating array and sampling metadata container passed to extractors.

`BaseFeatureExtractor` defines `supports()` and `extract()`.

### `StatisticalFeatureExtractor`

Calculates mean, median, standard deviation, variance, min, max, percentiles, IQR, and range for BVP, HR, EDA, and TEMP.

### `ACCFeatureExtractor`

Calculates configured statistics for X, Y, Z, and raw magnitude. Raw magnitude uses `sqrt(X²+Y²+Z²)` and includes gravity.

### `IBIDescriptiveFeatureExtractor` and `IBIHRVFeatureExtractor`

Descriptive IBI is available only for externally validated beat intervals. Grid-aligned IBI is skipped. HRV is explicitly out of scope and always skipped.

### `FeatureExtractionController`

**Responsibility:** select extractors and coordinate extraction for one signal, selected source rows/segments, or windows.

**Methods:** `extract_signal()`, `extract_selected()`, `extract_segments()`, `extract_window()`, `extract_windows()`, `extract_results_dataframe()`.

### `FeatureResult`, `FeatureTables`

`FeatureResult` stores status and feature counts. `FeatureTables` holds `window_features`, `segment_features`, `stage_features`, and `patient_features`.

`FeatureTables.export_csv(directory, overwrite=False)` exports all four tables and refuses to overwrite by default.

### `FeatureAggregator`

**Responsibility:** create segment, window, stage, and patient tables without averaging window results into stage/patient results.

**Method:** `aggregate_recording()`.

It directly selects source observations for stage and patient calculations. Overlapping windows therefore do not count as extra patient/stage observations.

## 4. Quality control details

### Default enabled checks

By default, only missing-value and timestamp-integrity checks run for every signal. Flatline, abrupt-change, and range checks are disabled unless configured for a signal in `check_parameters` or explicitly enabled globally in `enabled_checks`. A signal-specific `check_parameters` entry enables only that check for that signal; wildcard parameters enable it for every signal. Range still requires at least one bound to perform an evaluation.

Default exclusionary checks are missing values and timestamp integrity.
Use `exclusionary_checks_by_signal` to enable and exclude a check for just one signal. Explicitly adding an extra check to global `exclusionary_checks` makes it required for every signal and can make the combined mask unavailable where that check was not configured or evaluated; pair it with global enablement or wildcard configuration.

### Missing values

Flags NaN and infinity. For ACC, a row is invalid if any axis is nonfinite.

### Timestamp integrity

Uses the signal's storage sampling rate, then original sampling rate if no storage rate exists.

Default tolerance in `TimestampIntegrityCheck`: `1e-4` seconds.

Flags:

- nonfinite timestamps;
- duplicate timestamps;
- non-monotonic timestamps;
- gaps larger than one expected storage-grid period.

Intentional recording gaps can be identified through `segment_start_indices` and are not classified as sampling gaps at segment boundaries.

### Flatline

Defaults:

- `window_seconds=10`
- `min_variation=0`
- `min_samples=3`
- `axis=None`
- `timestamp_tolerance_seconds=1e-4`
- `allow_grid_aligned_ibi=False`

It ignores repeated 64 Hz rows by selecting representatives according to the signal's original sampling rate. It is diagnostic by default and is skipped for grid-aligned IBI.

BVP and EDA can have signal-specific parameters:

```python
QualityConfig(
    check_parameters={
        "flatline": {
            "BVP": {"window_seconds": 10.0, "min_variation": 0.0},
            "EDA": {"window_seconds": 30.0, "min_variation": 0.05},
        },
    },
)
```

The EDA threshold above is an example only, not a physiological threshold.

### Abrupt change

Defaults:

- no absolute threshold;
- no robust threshold;
- `axis=None`;
- timestamp tolerance `1e-4`.

With no threshold, this check is skipped. It can use:

- `absolute_threshold`;
- `robust_multiplier`;
- or both, in which case it uses the larger resulting threshold.

The robust threshold is median plus `robust_multiplier * 1.4826 * MAD`. It is diagnostic by default.

### Range

Defaults: lower and upper bounds are `None`, so the check is skipped. Bounds can differ by signal and/or ACC axis.

Example:

```python
QualityConfig(
    check_parameters={
        "range": {
            "EDA": {"lower": 0.0, "upper": 100.0},
        },
    },
    exclusionary_checks_by_signal={"EDA": frozenset({"range"})},
)
```

The 0-100 example is not a clinical threshold.

## 5. Preprocessing and window example

A 60-second window `[1000,1060)` assigned as N2:

1. `SignalPreprocessor` creates a mask for valid BVP/EDA values in `[1000,1060)`.
2. QC missing/timestamp masks remove excluded rows.
3. N2 stage selection restricts the window to N2 annotations.
4. `WindowGenerator` creates one 60-second time extent.
5. It computes stage coverage and signal grid coverage.
6. For BVP, 64 Hz storage should produce about 3840 expected grid rows.
7. For EDA, 4 Hz original data should contribute about 240 representative observations when independent-observation policy is used.
8. Repeated EDA grid values remain repeated stored rows but are sampled at an effective 4 Hz for independent-observation feature calculations.

If the window includes 20 seconds N2 and 40 seconds N3:

- `single_stage` rejects it;
- `majority_stage` assigns N3 if the majority threshold is met;
- `mixed_stage` assigns `Mixed`.

If 5 seconds is unannotated, the stage is rejected for insufficient PSG coverage unless a specific policy changes.

If a recording gap occurs inside the signal segment, the window may reject or include an incomplete status depending on `incomplete_policy`, and valid samples are preserved as separate segments.

## 6. Feature and aggregation interpretation

The statistical extractor provides these fields:

- `stored_rows`: stored 64 Hz grid rows represented;
- `valid_grid_rows`: finite and QC-selected grid rows;
- `candidate_observations`: representative observations under the active resampling policy;
- `valid_observations`: candidate observations that are finite and valid;
- `valid_data_percentage`: valid divided by candidate observations, multiplied by 100.

For BVP and EDA:

- BVP candidate observations are essentially 64 Hz data;
- EDA candidate observations are representative 4 Hz data;
- QC-excluded BVP/EDA rows do not contribute.

ACC output includes X, Y, Z and raw magnitude distributions.

IBI grid-aligned data is not treated as independent beats or used for HRV.

REM/NREM/sleep stage results are direct source-observation summaries:

- `R` -> REM;
- `N1/N2/N3` -> NREM;
- all N1/N2/N3/R -> sleep.

Overlapping windows remain separate in `window_features`. The stage/patient aggregation does not average or pool window-level values, so overlapping windows do not increase patient-level observation counts.

## 7. BVP-derived PRV

`src.prv.process_prv_cohort()` is a separate, resumable path that consumes saved final BVP QC artifacts. The saved QC configuration must include BVP and non-overlapping 30-second windows; per-participant manifests must still match the source recording and metadata. The processor loads one participant's BVP lazily, joins only adjacent accepted and stage-eligible windows, splits at non-finite samples or timestamp gaps, and performs pulse detection and PPI QC without changing the saved QC artifacts.

`PeakDetectionConfig` controls NeuroKit2 cleaning/detection. `PPIQualityConfig` controls absolute PPI bounds, neighboring relative-change flags, minimum interval counts, maximum flagged fraction, RMSSD requirements, and the suspicious-interval feature policy. `PRVWindowConfig` defaults to complete non-overlapping 300-second windows. The processor writes per-participant peaks, PPIs, window and segment diagnostics, plus participant medians and a QC summary, beneath `results/prv/<config_id>/`. Matching patient outputs can be resumed; stale or incomplete outputs require explicit overwrite approval. `calibrate_prv_subset()` detects peaks once and compares PPI configurations on a reproducible subset.

The features are BVP-derived PRV, not ECG HRV or grid-aligned IBI features. The 64 Hz BVP rate limits pulse timing resolution, and the starting thresholds are not clinical standards. The calibration notebook is descriptive only and does not perform AHI association modeling or remove outliers.
