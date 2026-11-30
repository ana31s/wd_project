# Pulse wave amplitude drops from wrist BVP

The PWA pipeline uses saved non-overlapping 30-second BVP QC windows and the existing PRV segment builder. W, R, N1, N2 and N3 are pooled. P and Missing are excluded. Rejected windows, non-finite samples and timestamp discontinuities split the original waveform into independent continuous segments. PRV peak timestamps and source indices are checked against those raw segments. A verified saved peak table avoids a second detection pass. When both peak artifacts are absent, the same NeuroKit2 detector runs once with the saved settings and version. Stale or partial peak artifacts are reported as failures. Peak fallback does not write to PRV.

## Pulse amplitude and quality

For each detected peak, search the original waveform between the previous peak (exclusive) and the current peak. Limit the search to the configured rise-time range before the peak. The minimum within that range must be a local trough. Amplitude is the original sample value at the systolic peak minus the original sample value at the trough. Peak and trough timestamps use source seconds. No amplitude normalization is applied.

`AmplitudeQCConfig` sets the minimum and maximum peak-to-trough rise time (default 0.06 and 0.60 s). Missing troughs, nonpositive or nonfinite amplitudes, and implausible troughs receive flags. The optional isolated-high-spike check flags a positive amplitude exceeding both adjacent valid amplitudes by the configured ratio (default 3). It uses the configured maximum beat gap to limit the comparison to neighboring pulses. Low positive amplitudes can remain valid. PPI flags and PRV-window acceptance have no role in amplitude QC.

## Drop detection

`DropDetectionConfig` uses the median of earlier valid, non-drop amplitudes in the preceding 30 seconds, after at least eight reference beats. The current beat is scored as `(baseline - amplitude) / baseline`. The baseline is frozen during a candidate reduction so that the reduction does not lower its own reference. The default event requires a reduction of at least 30%, at least five consecutive qualifying beats, and a first-to-last qualifying peak duration of 3–60 seconds. Set the maximum duration to `None` for an uncapped search. Invalid beats, segment boundaries, and intervals longer than the configured maximum beat gap (default 2 s) reset the baseline and end any candidate. A candidate that already qualifies at a boundary can be saved with its observed duration.

Optional merging compares the last qualifying peak of one accepted event to the first qualifying peak of the next (default merging is disabled). Merged events remain within one uninterrupted analyzable run and within the maximum duration. Their duration includes the recovery gap and their beat count counts qualifying beats only. Event depth is the largest relative reduction across qualifying beats in percent. The event table's baseline is the reference at its first qualifying peak.

The threshold and minimum beat count are motivated by [Hirotsu et al.](https://doi.org/10.1093/sleep/zsz322), who measured PWA as peak minus nadir using finger PPG and characterized sustained drops during sleep. Their algorithm uses derivative and variance information, different event boundaries and a sleep-time denominator. The rolling-median wrist BVP method here is exploratory.

## Patient-level outputs and exposure

Eligible BVP duration is the sum of the saved stage-eligible BVP window bounds before signal rejection. Analyzable duration sums peak-to-peak intervals whose endpoints both have usable amplitude and a baseline within the same continuous run. Edges, baseline warm-up, gaps and invalid measurements therefore contribute no exposure. The drop index divides event count by analyzable hours. Event depth and duration are summarized by medians over pooled events.

`PWAConfig` requires both a minimum analyzable duration (default 300 s) and a minimum fraction of stage-eligible time (default 10%). At sufficient coverage, a patient with no events has an index of zero and missing depth and duration. Insufficient or failed processing yields missing values for all three features and retains the patient row. QC counts, times and coverage percentages are saved separately.

In [notebook 04](../notebooks/04_bvp_prv_calibration.ipynb), point `SAVED_PRV_DIR_FOR_PWA` to an existing run and enter 5–10 IDs in `PWA_SUBSET_IDS`. Compare the named settings in the table and linked participant plots. Select one short segment interval or event to inspect the original waveform, landmarks and flagged measurements. Pick the final configuration after reviewing plausibility, coverage and stability across settings.

Set `FINAL_PWA_CONFIGURATION` and turn on `RUN_PWA_FULL_COHORT` to save the final run. Calibration writes `configuration_comparison.csv` and its manifest under `results/pwa/calibration/`. Final output goes to `results/pwa/final/<config_id>/`, with `config.json`, `input_manifest.json`, per-participant `beat_amplitudes/` and `events/`, `patient_pwa_features.csv`, and `pwa_qc_summary.csv`. The manifest links the raw recording, metadata, saved QC, peak cache and generated files by hash. Use the manifest and QC summary for the latest completed run when reusing an output directory. Keep outputs containing participant information local.

```python
from src.pwa.analysis import merge_pwa_patient_features

combined = merge_pwa_patient_features(patient_prv_features, patient_pwa_features)
```

The join validates one row per ID, keeps every row on the left, and adds only the three PWA features.

Wrist amplitude depends on sensor placement, contact pressure, motion and local perfusion. Cleaned-signal peak timing can be offset from the raw systolic maximum. The stable-history assumption can miss reductions already underway at a segment start and can retain an obsolete baseline through a long amplitude shift. Review these cases during calibration. These settings and measurements have no established diagnostic validity for wrist BVP.
