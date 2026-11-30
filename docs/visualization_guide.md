# QC and feature visualization guide

The visualization modules collect existing pipeline results. They do not rerun QC or feature algorithms and do not modify source data.

## QC interval collection

```python
from src.visualization.qc_explorer import collect_qc_windows, collect_qc_intervals

window_intervals = collect_qc_windows(
    windows,
    qc_reports,
    stages=["N1", "N2", "N3", "R"],
)

event_intervals = collect_qc_intervals(
    windows,
    qc_reports,
    stages=["N1", "N2", "N3", "R"],
)
```

`collect_qc_windows()` preserves windows that contain:

- a failed diagnostic or structural QC result;
- an exclusionary QC finding;
- a rejected stage or signal window.

`collect_qc_intervals()` uses existing QC `flagged_intervals` and sample masks. It does not fabricate events when the check has no interval granularity.

By default, stage selection should exclude P and Missing. Pass a list explicitly for reproducible filtering.

When a window overlaps P or Missing and also includes a selected stage, its `stage_composition` is retained. The collector does not keep the whole window if overlap removes it from the explicit stage selection.

## Interval merging

```python
from src.visualization.qc_explorer import merge_qc_intervals

merged = merge_qc_intervals(
    event_intervals,
    merge_overlaps=True,
    merge_adjacent=True,
    merge_gap_seconds=1.0,
)
```

Merging uses real seconds. Rejection reasons, window IDs, signals, check names, and original QC intervals remain in the table. Adjacent/overlapping window findings do not increase unique flagged sample counts twice.

## Plotting a QC interval

```python
from src.visualization.qc_explorer import plot_qc_interval

fig, axes = plot_qc_interval(
    merged.iloc[0],
    recording=recording,
    raw_signals={"BVP": bvp, "EDA": eda},
    psg_labels=recording.psg_labels,
    qc_reports=qc_reports,
    context_before_seconds=30,
    context_after_seconds=30,
)
```

The function returns Matplotlib objects and never calls `plt.show()` automatically. It loads only channels requested for an interval when supplied a recording and no preloaded signal mapping.

Use `show_apnea_events=True` only to display existing sample-level respiratory flags. A contiguous respiratory flag run is not automatically converted into a validated clinical event.

## Window-level feature collection

```python
from src.visualization.feature_explorer import (
    collect_window_features,
    describe_features,
)

tidy = collect_window_features(
    feature_tables.window_features,
    stages=["R", "N1", "N2", "N3"],
)

summary = describe_features(tidy, grouping="grouped")
```

The function copies existing feature rows into a tidy table. It does not recompute features.

Stage mapping:

- W → Wake
- R → REM
- N1/N2/N3 → NREM
- P and Missing are excluded unless explicitly supported
- Mixed is retained as `Mixed`; it is not assigned to REM or NREM

Descriptive statistics accept `grouping="none"`, `"stage"`, or `"grouped"`. The `contributing_patients` count is separate from window count.

## Feature distributions

```python
from src.visualization.feature_explorer import plot_feature_distribution

fig, axes = plot_feature_distribution(
    tidy,
    signal="EDA",
    feature="mean",
    stages=["R", "N1", "N2", "N3"],
    stage_mode="grouped",
)
```

### Grouped mode

Shows Wake, REM, and NREM only when represented by the selected stages.

### Individual mode

Shows original labels W, N1, N2, N3, and R.

### Combined mode

Uses exactly the explicit stage set:

- R/N1/N2/N3 combines REM and NREM;
- R alone is REM-only;
- N2/N3 combines NREM only;
- W/R/N1/N2/N3 combines all selected sleep/wake groups.

NaN values are omitted from plots and reported in the summary text. Extreme values remain visible. Constant features are allowed.

## Feature versus coverage

```python
from src.visualization.feature_explorer import plot_feature_vs_coverage

fig, axis = plot_feature_vs_coverage(
    tidy,
    signal="EDA",
    feature="mean",
    stages=["R", "N1", "N2", "N3"],
    stage_mode="grouped",
)
```

The x-axis is the existing window valid coverage fraction. Missing coverage is not silently treated as zero.

## Batch plots

```python
generated, skipped = plot_all_features(
    tidy,
    signals=["BVP", "EDA"],
    stages=["R", "N1", "N2", "N3"],
    stage_mode="grouped",
    minimum_observations=5,
    max_plots=10,
)
```

Set `save_dir` to export PNG files. Existing files are protected unless `overwrite=True`. `display=False` closes figures after saving; notebook display should set `display=True`.

## Window-level versus patient-level data

Window-level distributions are exploratory. Do not interpret overlapping window counts as independent patients.

Use existing `FeatureTables.patient_features` for patient-level values. Convert them only with [feature-explorer patient conversion](../src/visualization/feature_explorer.py) if a long-format patient plot is needed. Label each plot clearly with its aggregation level.

Coverage terminology:

- available source rows: stored grid rows or observed window rows;
- QC-valid rows: finite, policy-valid window rows;
- grid coverage: QC-valid grid rows divided by expected grid rows;
- independent observation count: cadence-aware representative observations where supported;
- accepted windows: stage and signal window status.
