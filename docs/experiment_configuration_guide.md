# DREAMT experiment configuration guide

This guide describes only configuration options implemented in the current Phase A-D pipeline.
It does not define physiological thresholds or add new analysis APIs.

## 1. Recommended baseline

A conservative baseline is:

```python
from src.config import (
    DataConfig,
    FeatureConfig,
    PreprocessingConfig,
    PSGConfig,
    QualityConfig,
    WindowConfig,
)

data_config = DataConfig(
    dataset_dir=Path("/absolute/path/to/DREAMT"),
)
psg_config = PSGConfig(
    excluded_stages=frozenset({"P", "Missing"}),
    unknown_stage_policy="reject_for_stage_analysis",
    transition_policy="reject",
    epoch_duration_seconds=30.0,
)
quality_config = QualityConfig()
preprocessing_config = PreprocessingConfig(
    enabled_operations=frozenset({
        "qc_mask",
        "interval_selection",
        "stage_selection",
    }),
    selected_stages=frozenset({"N1", "N2", "N3", "R"}),
)
window_config = WindowConfig(
    duration_seconds=60.0,
    step_seconds=30.0,
    allowed_stages=frozenset({"N1", "N2", "N3", "R"}),
    stage_assignment_policy="majority_stage",
    minimum_majority_coverage=0.5,
    incomplete_policy="reject",
)
feature_config = FeatureConfig(
    enabled_signals=frozenset({"BVP", "EDA"}),
    enabled_extractors=frozenset({"statistical"}),
    statistics=("mean", "median", "std", "iqr"),
    ddof=0,
    resampling_policy="independent_observations",
    minimum_valid_observations=1,
    minimum_valid_coverage=None,
    include_rejected_windows=False,
    output_levels=frozenset({"window", "segment", "stage", "patient"}),
)
```

This baseline:

- preserves P exclusion, with W retained unless explicitly excluded;
- rejects Missing labels from stage assignment;
- applies only missing-value and timestamp QC by default;
- keeps flatline and abrupt-change flags diagnostic;
- skips range QC unless bounds are configured;
- uses 60-second windows every 30 seconds;
- uses representative observations for lower-frequency signals;
- does not require a universal valid-coverage threshold.

## 2. How to construct and pass settings

The classes are frozen dataclasses. Create each value once, then pass it to the matching public class:

| Configuration | Passed to |
|---|---|
| `DataConfig` | `PatientRepository` |
| `PSGConfig` | `PatientRepository` or `PSGLabels` |
| `QualityConfig` | `QualityController` |
| `PreprocessingConfig` | `SignalPreprocessor` |
| `WindowConfig` | `WindowGenerator` |
| `FeatureConfig` | `FeatureExtractionController` or `FeatureAggregator` |

Example:

```python
from src.io.patient_repository import PatientRepository
from src.quality import QualityController

repository = PatientRepository(data_config, psg_config)
qc = QualityController(config=quality_config)
```

If `PatientRepository.get_patient()` is given a `PSGLabels` object, it uses that object in `NightRecording`.

## 3. Scientific settings versus implementation settings

Scientific settings affect interpretation or the analytic sample:

- PSG excluded/allowed stages;
- unknown-stage policy;
- stage-transition and epoch policies;
- window duration and step;
- stage assignment policy;
- minimum valid coverage;
- minimum valid observations;
- QC thresholds;
- QC exclusion policy;
- feature selection;
- lower-frequency resampling policy;
- statistical `ddof`;
- feature stage groups.
- AHI category thresholds.

Technical settings control access or implementation behavior:

- `dataset_dir`, `participant_info_path`, `recording_dir`, `recording_suffix`;
- `chunk_size`;
- `storage_sampling_rate`;
- `epoch_origins`;
- `boundary_tolerance_seconds`;
- timestamp tolerances;
- `enabled_operations`;
- `output_levels`;
- `feature_name_template`;
- `include_rejected_windows`.

Technical settings should still be recorded because they are needed to reproduce an experiment.

## 4. Settings that alter scientific conclusions

Review these especially carefully before comparing participants or patient groups:

1. `PSGConfig.excluded_stages` and `WindowConfig.allowed_stages`
2. `PSGConfig.unknown_stage_policy`
3. `PSGConfig.epoch_origin_seconds` or explicit epoch intervals
4. `WindowConfig.stage_assignment_policy`
5. `WindowConfig.minimum_majority_coverage`
6. `WindowConfig.minimum_valid_coverage`
7. `FeatureConfig.minimum_valid_observations`
8. `FeatureConfig.minimum_valid_coverage`
9. `QualityConfig.exclusionary_checks`
10. signal-specific QC thresholds
11. `FeatureConfig.resampling_policy`
12. `FeatureConfig.statistics`, `ddof`, and stage groups
13. `AHIClassificationConfig` thresholds

For publication or comparison across a cohort, keep local paths, suffixes, and chunk sizes fixed and use the same settings for every participant.

## 5. Settings to keep fixed for a sensitivity analysis

Unless the experiment specifically varies them, keep fixed:

- storage sampling rate;
- PSG epoch duration;
- participant-specific epoch origins;
- QC threshold parameters;
- window duration and step;
- allowed sleep stages;
- feature names and units;
- resampling policy;
- `ddof`;
- missing-stage policy;
- filename/schema assumptions.

Do not vary a scientific setting and a second scientific setting simultaneously unless the notebook reports the full factorial design.
For example, a 60-second versus 30-second window test should use the same stage selection and QC policy.

## 6. Quality-control configuration

Missing-value and timestamp-integrity checks run for every signal by default and are exclusionary. Other checks are skipped unless configured for a signal in `check_parameters` or explicitly enabled globally. A configured check is diagnostic unless added to `exclusionary_checks_by_signal` for that signal. To make an additional check exclusionary globally, configure it for every signal (or enable it globally) and include it in global `exclusionary_checks`; otherwise, some signals may not have an evaluated mask.

```python
quality_config = QualityConfig(
    check_parameters={
        "flatline": {
            "EDA": {"window_seconds": 30.0, "min_variation": 0.05},
        },
        "range": {
            "EDA": {"lower": 0.0, "upper": 100.0},
        },
    },
    exclusionary_checks_by_signal={
        "EDA": {"flatline", "range"},
    },
)
```

This enables flatline and range only for EDA and makes them rejection criteria only for EDA. To configure one check for all signals, use the `"*"` key inside that check's `check_parameters` mapping. The merge order is wildcard first, then exact signal name. Exact settings replace wildcard values.
Only enable a range with bounds justified for the DREAMT interpretation. The BVP/EDA example above adds a threshold only to demonstrate configuration; it is not a validated physiological threshold.

Useful flatline parameters are:

- `window_seconds`
- `min_variation`
- `min_samples`
- `axis`
- `timestamp_tolerance_seconds`
- `allow_grid_aligned_ibi`

Useful abrupt-change parameters are:

- `absolute_threshold`
- `robust_multiplier`
- `axis`
- `timestamp_tolerance_seconds`

Useful range parameters are `lower`, `upper`, and `axis`.

Range check values must be finite numbers. A lower bound or upper bound may be used alone.

## 7. PSG configuration and stage selection

`PSGConfig.excluded_stages` is the default source for eligible stages only when `WindowConfig.allowed_stages is None`.
If `allowed_stages` is explicitly set, it is an intentional override.

Examples:

```python
# default: P excluded, W remains eligible
psg_config = PSGConfig(excluded_stages=frozenset({"P", "Missing"}))
window_config = WindowConfig(
    duration_seconds=60,
    allowed_stages=None,
)

# explicit sleep-only selection
window_config = WindowConfig(
    duration_seconds=60,
    allowed_stages=frozenset({"N1", "N2", "N3", "R"}),
)

# include P explicitly
psg_config = PSGConfig(excluded_stages=frozenset())
window_config = WindowConfig(
    duration_seconds=60,
    allowed_stages=frozenset({"P"}),
)
```

Do not add `Missing` to `allowed_stages` and assume it is included. Missing label handling is controlled by `unknown_stage_policy`:

- `"reject_for_stage_analysis"`: window rejected;
- `"allow"`: `Missing` is assigned as a stage only as an explicit data diagnostic.

Mixed and transition behavior is governed by `transition_policy` and `stage_assignment_policy`:

- `PSGConfig.transition_policy` describes configured behavior in PSG helper methods such as `get_stage_for_window()`;
- window assignment uses `WindowConfig.stage_assignment_policy`.

In the window generator:

- `single_stage`: one stage must cover the complete window;
- `majority_stage`: one stage must exceed `minimum_majority_coverage`;
- `mixed_stage`: assign `"Mixed"` for multiple known stages.

With equal stage durations in a majority window, the implementation rejects it as `"no_unique_majority"` rather than choosing arbitrarily.

## 8. Window coverage and rejection

`WindowConfig.minimum_valid_coverage` compares valid grid-row coverage against the expected grid-row count.

The coverage value is not an independent-observation fraction. Grid rows for HR, EDA, TEMP, and IBI can repeat or represent lower-rate data.
Use it carefully and interpret it together with `independent_observation_count`.

With `incomplete_policy="reject"`:

- short final windows;
- missing samples at the start or end;
- recording discontinuities;
- stage transition restrictions;
- PSG gaps;
- insufficient valid coverage

can produce rejection reasons.

With `incomplete_policy="include"`:

- incomplete or discontinuous windows remain available;
- `status="incomplete"` and `accepted=True` are possible;
- feature extraction can proceed according to `include_rejected_windows`.

`FeatureConfig.include_rejected_windows=False` is the conservative default.

## 9. Feature configuration

Supported statistical signals are BVP, HR, EDA, and TEMP.
ACC has per-axis and raw-magnitude features.
IBI supports only optional descriptive features for externally validated beat intervals; HRV is explicitly skipped.

Available statistics:

`mean`, `median`, `std`, `variance`, `min`, `max`, `q05`, `q25`, `q75`, `q95`, `iqr`, `range`.

`ddof=0` uses population variance and standard deviation.

`resampling_policy="independent_observations"` selects representative rows in continuous segments using each signal's original sampling rate.
`resampling_policy="stored_grid"` uses every stored 64 Hz row and should be used only when a grid-row summary is explicitly intended.

Output levels:

- `window`: one row per window, signal, and extractor;
- `segment`: pooled distributional features over selected contiguous segments;
- `stage`: direct stage/group feature results;
- `patient`: one patient row with feature and coverage columns.

Feature stage groups default to:

- `REM`: R;
- `NREM`: N1, N2, N3;
- `sleep`: NREM plus REM;
- `eligible`: Wake plus REM and NREM (W, R, N1, N2, N3).

The individual stage names R, N1, N2, and N3 are also produced.

## 10. Documenting an experiment

Record:

1. dataset path or deidentified data-location description;
2. exact participant IDs and cohort inclusion rules;
3. PSG epoch origin source and any explicit epoch intervals;
4. `PSGConfig`;
5. `QualityConfig`, including wildcard and exact signal parameters;
6. `PreprocessingConfig`;
7. `WindowConfig`;
8. `FeatureConfig`;
9. software/Python and package versions;
10. git commit or release;
11. participant exclusion and missing-data counts.

A practical settings record can be serialized as dataclass `asdict()` output, but include derived values such as:

- patient count;
- rejected window count;
- missing-stage count;
- feature status counts.

Do not claim settings from a notebook variable if the variable was changed after execution.
Re-execute top to bottom or export the effective settings into a record.

## 11. Common configuration mistakes

- Leaving `QualityConfig.exclusionary_checks` empty or inconsistent with preprocessing.
- Adding range thresholds without calibrating or documenting them.
- Making flatline or abrupt-change checks exclusionary without reviewing real recordings.
- Treating grid-row coverage as independent-observation coverage.
- Setting `allowed_stages={"N1","N2","N3","R"}` but forgetting that an explicit `P` policy can differ.
- Assuming `Missing` is a sleep stage.
- Using explicit epoch origins without verifying sign and boundary alignment.
- Setting a window coverage threshold and also assuming rejected windows remain in stage/patient aggregation.
- Including rejected windows with `include_rejected_windows=True` and then interpreting them as valid observations.
- Enabling `stored_grid` without declaring that grid-row weighting is intentional.
- Using `ibi_descriptive` or `hrv` on grid-aligned IBI.
- Comparing window-level means directly as if each window were independent evidence.
- Adding overlapping windows and assuming patient-level aggregation averages all window results; the patient/stage code aggregates directly from source observations.
- Changing `ddof` and not documenting whether variance is population or sample.
- Exporting existing feature files with `export_csv()` and forgetting `overwrite=True`.

## 12. Simple sensitivity analyses

### QC sensitivity

Run baseline and a separately named threshold setting:

```python
baseline = QualityConfig()
sensitivity = QualityConfig(
    check_parameters={
        "flatline": {
            "EDA": {"window_seconds": 30.0, "min_variation": 0.05},
        },
    },
)
```

Compare:

- exclusion counts;
- final valid coverage;
- rejected window counts;
- feature-level changes.

Keep the threshold descriptive and report it as a sensitivity choice unless it has a documented study-specific justification.

### Coverage sensitivity

Use separate `WindowConfig` instances:

- `minimum_valid_coverage=None`
- `minimum_valid_coverage=0.8`

Keep every other setting fixed and compare rejected windows and patient feature coverage.

### Stage sensitivity

Compare:

- N1/N2/N3/R;
- N2/N3/R;
- or explicit P/W inclusions.

This is a scientific comparison, not merely a technical filter.

### Window sensitivity

Use 60/30 and 30/30 windows only as a controlled example:

```python
WindowConfig(duration_seconds=60, step_seconds=30)
WindowConfig(duration_seconds=30, step_seconds=30)
```

Compare window and patient-level coverage, but do not pool overlapping window means as independent observations at the patient level.

### Feature sensitivity

Compare default statistical fields with a smaller set:

```python
FeatureConfig(statistics=("mean", "median", "iqr"))
```

Keep extraction, QC, and windows fixed.
