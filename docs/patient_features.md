# Patient feature generation and exploration

Use the project Python environment and open [05 Patient Feature Generation](../notebooks/05_patient_feature_generation.ipynb). Its configuration cell selects participants, input IDs, feature statistics, cohort thresholds, cache behavior and output paths. The default matched inputs are QC `4af8c09908fd`, PRV `7dc328e4d8cb` and PWA `4e6c64d0fd48`. Set `RUN_GENERATION=True` for a new export. Choose a new output directory for a different cohort or enable `OVERWRITE` to replace an existing export deliberately. The default output and cache directory is Git-ignored and intended for local use.

The saved general QC contains window decisions and flags. On a feature-cache miss, generation reconstructs the sample mask using only the exclusionary and configured active checks from the exact saved policy, then extracts from the saved accepted windows for each signal. The finalized QC, PRV and PWA runs are read-only inputs. Missing finalized participant artifacts produce unavailable diagnostics and missing feature values. Stale artifacts fail validation. A valid feature-cache hit skips loading the waveform and PSG annotations for that participant. Source hashes are checked on every run.

## Feature matrix

`patient_features.csv` contains one row per participant, keyed by `patient_id`. Participant fields are `ahi`, `ahi_binary`, `ahi_three_category`, `age`, `sex`, `bmi` and `hypertension_status`. Hypertension history has reported, not reported and unknown categories. Not reported describes the available history text.

| Source | Columns or measures |
|---|---|
| HR | `hr_mean_median_eligible`, `hr_mean_iqr_eligible` |
| ACC | `acc_magnitude_std_median_eligible`, `acc_magnitude_std_iqr_eligible` |
| EDA | `eda_mean_median_eligible`, `eda_std_median_eligible` |
| TEMP | `temp_mean_median_eligible`, `temp_mean_iqr_eligible` |
| BVP | `bvp_std_median_eligible` |
| Cohort-relative | `acc_high_activity_pct`, `hr_high_hr_pct`, `eda_high_variability_pct` |
| PRV | `bvp_prv_rmssd_median_ms`, `bvp_prv_sdnn_median_ms` |
| PWA | `bvp_pwa_drop_index_per_hour`, `bvp_pwa_drop_median_depth_pct`, `bvp_pwa_drop_median_duration_s` |

Window statistics reuse the project extractors, configured by default for independent observations and population SD. ACC magnitude uses the source 1/64 g units and includes gravity. All features pool eligible W, R, N1, N2 and N3. Eligible mixed-stage windows are included. The definition file records units, aggregation, QC dependency and interpretation for every column.

The custom features use the median of the participant-specific 75th percentiles of window ACC magnitude SD, mean HR and EDA SD. A participant needs at least 10 finite accepted-window values for the metric to contribute a quantile and receive a percentage. Each qualifying participant contributes one quantile. The output is 100 times the number of their valid windows strictly above the common threshold divided by their valid window count. Settings can change the source metric, quantile, cohort aggregation, comparison and required window count. `custom_thresholds.json` records the resulting thresholds, individual quantiles, counts and cohort definition. These are cohort-relative measurements.

## QC table

All durations are in seconds. Every percentage with an unavailable or zero denominator is missing. Reason fields identify unavailable inputs and empty denominators.

| Field family in `patient_qc_summary.csv` | Definition |
|---|---|
| `*_general_qc_eligible_windows`, `accepted_windows`, `rejected_windows` | Saved stage-eligible window counts and signal-specific QC decisions |
| `*_general_qc_accepted_pct`, `rejected_pct` | Accepted or rejected count divided by that signal's stage-eligible count |
| `*_general_qc_eligible_duration_s`, `accepted_duration_s` | Sum of eligible or accepted saved window spans |
| `*_general_qc_valid_sample_duration_s`, `continuous_segments`, `longest_segment_s` | Continuous valid observed runs within accepted windows, split at rejected time, invalid samples and timestamp gaps |
| `prv_*_windows`, `prv_qc_*_pct` | Saved complete 300-second PRV windows, with each percentage divided by eligible PRV window count |
| `prv_detected_peaks`, `prv_*_ppi`, `prv_*_ppi_pct` | Peak count and mutually exclusive valid, suspicious and invalid PPI counts. PPI percentages use detected PPI as the denominator |
| `prv_accepted_duration_s`, `prv_analyzable_coverage_pct` | Sum of accepted PRV window spans and its percentage of eligible BVP window duration |
| `pwa_*_amplitudes`, `pwa_evaluated_pulses`, `pwa_*_amplitude_pct` | Valid or invalid amplitudes divided by evaluated pulse count for percentages |
| `pwa_eligible_bvp_duration_s`, `pwa_analyzable_duration_s`, `pwa_analyzable_coverage_pct`, `pwa_detected_drops` | Saved PWA exposure and events. Coverage divides analyzable time by eligible BVP window duration |
| `original_recording_duration_s`, `observed_recording_duration_s` | Source timeline extent and observed interval duration, respectively. The latter excludes gaps |
| `eligible_stage_duration_s`, `excluded_stage_duration_s` | Observed PSG interval durations for W/R/N1–N3 and P/Missing, respectively |

Open [06 Patient Feature Exploration](../notebooks/06_patient_feature_exploration.ipynb) and point `GENERATION_DIR` at the completed export. The notebook verifies file hashes, displays descriptive plots and QC, reports pairwise Spearman sample sizes, and flags outliers for review. Its validation summary is displayed in the notebook. Enable `SAVE_VALIDATION_REPORT` to write a local `exploration_validation.json`. The generation manifest identifies the input artifacts, cohort, versions, settings and output hashes. The notebooks ship with empty cell outputs to keep participant records local.
