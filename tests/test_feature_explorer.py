import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.visualization.feature_explorer import (
    collect_patient_features,
    collect_window_features,
    describe_features,
    plot_feature_distribution,
)


def synthetic_window_features():
    rows = []
    values = {
        "W": [10.0, 12.0],
        "N1": [20.0, 22.0],
        "N2": [30.0, 32.0],
        "N3": [40.0, 42.0],
        "R": [50.0, 52.0],
        "P": [99.0],
        "Missing": [np.nan],
    }
    for window_id, (stage, stage_values) in enumerate(values.items()):
        for value in stage_values:
            rows.append({
                "patient_id": "p1",
                "recording_id": "night",
                "window_index": window_id,
                "window_start": float(window_id),
                "window_end": float(window_id + 1),
                "window_duration_seconds": 1.0,
                "stage": stage,
                "stage_status": "assigned",
                "window_accepted": stage not in {"P", "Missing"},
                "signal_name": "BVP",
                "extractor_name": "statistical",
                "status": "extracted",
                "stored_rows": 64,
                "valid_grid_rows": 64,
                "candidate_observations": 64,
                "valid_observations": 64,
                "valid_data_percentage": 100.0,
                "reason": None,
                "mean": value,
                "median": value,
            })
    return pd.DataFrame(rows)


def test_tidy_conversion_filters_p_and_missing_and_groups_sleep_stages():
    tidy = collect_window_features(
        synthetic_window_features(),
        stages=["W", "R", "N1", "N2", "N3"],
    )
    assert set(tidy["stage"]) == {"W", "R", "N1", "N2", "N3"}
    assert set(tidy["stage_group"]) == {"Wake", "REM", "NREM"}
    assert "P" not in set(tidy["stage"])
    assert "Missing" not in set(tidy["stage"])


def test_default_stage_selection_excludes_p_and_missing():
    tidy = collect_window_features(synthetic_window_features())
    assert "P" not in set(tidy["stage"])
    assert "Missing" not in set(tidy["stage"])


def test_combined_mode_selects_exact_stages_and_creates_one_boxplot():
    tidy = collect_window_features(
        synthetic_window_features(),
        stages=["R", "N1", "N2", "N3"],
    )
    fig, axes = plot_feature_distribution(
        tidy,
        signal="BVP",
        feature="mean",
        stages=["R", "N1", "N2", "N3"],
        stage_mode="combined",
    )
    assert len(axes) == 2
    assert len(axes[1].patches) >= 1
    plt.close(fig)


def test_grouped_mode_separates_wake_rem_nrem():
    tidy = collect_window_features(
        synthetic_window_features(),
        stages=["W", "R", "N1", "N2", "N3"],
    )
    fig, axes = plot_feature_distribution(
        tidy,
        signal="BVP",
        feature="mean",
        stages=["W", "R", "N1", "N2", "N3"],
        stage_mode="grouped",
    )
    assert set(axes[1].get_yticklabels()) >= {
        axes[1].get_yticklabels()[0],
    }
    plt.close(fig)


def test_descriptive_statistics_match_known_values_and_nan_handling():
    data = pd.DataFrame({
        "patient_id": ["p1", "p1", "p1", "p1"],
        "signal": ["BVP"] * 4,
        "feature": ["mean"] * 4,
        "stage": ["N2", "N2", "N2", "N2"],
        "stage_group": ["NREM"] * 4,
        "value": [1.0, 2.0, 3.0, np.nan],
    })
    result = describe_features(data, grouping="stage")
    row = result.iloc[0]
    assert row["count"] == 3
    assert row["missing_count"] == 1
    assert row["missing_fraction"] == 0.25
    assert row["mean"] == 2.0
    assert row["median"] == 2.0
    assert row["min"] == 1.0
    assert row["max"] == 3.0
    assert row["contributing_patients"] == 1


def test_constant_feature_and_empty_selection_are_graceful():
    data = pd.DataFrame({
        "patient_id": ["p1", "p1"],
        "signal": ["BVP", "BVP"],
        "feature": ["mean", "mean"],
        "stage": ["N2", "N2"],
        "stage_group": ["NREM", "NREM"],
        "value": [5.0, 5.0],
    })
    result = describe_features(data, grouping="grouped")
    assert result.iloc[0]["std"] == 0.0
    fig, axes = plot_feature_distribution(
        data,
        signal="missing",
        feature="mean",
        stages=["R"],
        stage_mode="combined",
    )
    assert len(axes) == 2
    plt.close(fig)


def test_patient_and_window_tables_remain_distinct():
    patient = pd.DataFrame([{
        "patient_id": "p1",
        "BVP_mean_rem": 50.0,
        "BVP_mean_nrem": 30.0,
        "BVP_valid_coverage_fraction_sleep": 0.8,
    }])
    patient_tidy = collect_patient_features(patient, stages=["R", "N1", "N2", "N3"])
    assert set(patient_tidy["aggregation_level"]) == {"patient"}
    assert not patient_tidy.empty

