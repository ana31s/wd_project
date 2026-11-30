"""Synthetic patient-level tests for filtering, inference and plots."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.analysis.association import (
    adjust_bh, group_descriptives, prepare_analysis, run_continuous_tests, run_gender_tests,
)
from src.analysis.plots import plot_ahi_scatter, plot_gender, plot_group_distribution


def synthetic():
    return pd.DataFrame({
        "ahi": [2, 4.9, 5, 14.9, 15, 23],
        "ahi_binary": ["<15"] * 4 + [">=15"] * 2,
        "ahi_three_category": ["<5", "<5", "5-<15", "5-<15", ">=15", ">=15"],
        "AGE": [21, 23, 24, 30, 32, 33], "BMI": 25, "GENDER": ["F", "M"] * 3,
        "temp_mean_median_eligible": [25, 26, 28, 29, 30, 31],
        "hr_mean_median_eligible": [62, 63, 64, 65, 66, 67],
        "bvp_prv_sdnn_median_ms": [80, 81, 82, 83, 84, 85],
        "bvp_pwa_drop_index_per_hour": [0, 1, 2, 3, 4, 5],
        "temp_general_qc_accepted_pct": [19.9, 20, np.nan, 99, 99, 99],
        "hr_general_qc_accepted_pct": 100,
        "prv_analyzable_coverage_pct": [19, 20, 30, 40, 50, 60],
        "prv_qc_accepted_pct": 100,
        "pwa_analyzable_coverage_pct": [40, 19, 30, 40, 50, 60],
        "pwa_valid_amplitude_pct": 100,
    }, index=pd.Index(list("abcdef"), name="patient_id"))


def test_signal_specific_filtering_threshold_manual_log_and_preservation():
    frame = synthetic()
    original = frame.copy()
    names = ["temp_mean_median_eligible", "hr_mean_median_eligible", "bvp_prv_sdnn_median_ms",
             "bvp_pwa_drop_index_per_hour"]
    definitions = {key: {"signal": signal} for key, signal in zip(names, ["TEMP", "HR", "BVP", "BVP"])}
    filtered, log, audit = prepare_analysis(
        frame, definitions, excluded_features=[],
        manual_invalid_values=[{"patient_id": "d", "feature": names[1], "reason": "Artifact"}],
    )
    assert filtered.index.equals(frame.index)
    pd.testing.assert_frame_equal(frame, original)
    assert pd.isna(filtered.at["a", names[0]]) and filtered.at["b", names[0]] == 26
    assert filtered.at["c", names[0]] == 28
    assert pd.isna(filtered.at["a", names[2]]) and filtered.at["b", names[2]] == 81
    assert pd.isna(filtered.at["b", names[3]]) and filtered.at["a", names[3]] == 0
    assert filtered.at["a", names[1]] == 62 and pd.isna(filtered.at["d", names[1]])
    assert log["rule"].value_counts().to_dict() == {"low_coverage": 3, "missing_coverage": 1, "manual": 1}
    row = log.loc[log["reason"].eq("Artifact")].iloc[0]
    assert row["original_value"] == 65 and pd.isna(row["new_value"]) and row["changed"]
    assert audit.set_index("feature").loc[names[0], "coverage_missing_n"] == 1
    masked, flags, audit = prepare_analysis(
        frame.drop(columns="temp_general_qc_accepted_pct"), definitions, excluded_features=[],
        missing_coverage="mask",
    )
    assert masked[names[0]].isna().all()
    assert flags["reason"].eq("Expected coverage column absent").sum() == len(frame)
    assert not audit.set_index("feature").loc[names[0], "coverage_column_present"]
    with pytest.raises(ValueError, match="Unknown manual override"):
        prepare_analysis(frame, definitions, excluded_features=[],
                         manual_invalid_values=[{"patient_id": "unknown", "feature": names[0], "reason": "x"}])
    with pytest.raises(ValueError, match="prespecified"):
        prepare_analysis(frame.assign(ahi=15), definitions, excluded_features=[])


def test_continuous_tests_and_effect_sizes():
    frame = synthetic()
    mann, kruskal, spearman = run_continuous_tests(frame, ["AGE", "BMI"])
    assert mann.loc[0, "statistic"] == 8
    assert mann.loc[0, "rank_biserial"] == 1
    assert mann.loc[0, "p_raw"] == pytest.approx(stats.mannwhitneyu(
        [32, 33], [21, 23, 24, 30], method="asymptotic").pvalue)
    known_h = stats.kruskal([21, 23], [24, 30], [32, 33]).statistic
    assert kruskal.loc[0, "statistic"] == pytest.approx(known_h)
    assert kruskal.loc[0, "epsilon_squared"] == pytest.approx(known_h / 5)
    assert spearman.loc[0, "rho"] == 1
    assert all(pd.isna(table.loc[1, "p_raw"]) for table in (mann, kruskal, spearman))
    sparse = frame.assign(AGE=[np.nan] * 5 + [40])
    assert run_continuous_tests(sparse, ["AGE"])[0].loc[0, "status"] == "insufficient_group_size"
    row = run_continuous_tests(sparse, ["AGE"])[2].iloc[0]
    assert row["n"] == 1 and pd.isna(row["p_raw"])
    assert group_descriptives(sparse, ["AGE"])["n"].tolist() == [0, 1, 0, 0, 1]


def test_gender_chi_square_and_fdr_with_undefined_values():
    frame = synthetic()
    frame["GENDER"] = ["F", "F", "M", "M", "M", None]
    gender, cells = run_gender_tests(frame)
    assert gender["n"].tolist() == [5, 5]
    statistic = stats.chi2_contingency([[2, 0], [2, 1]], correction=False).statistic
    assert gender.loc[0, "chi_square"] == pytest.approx(statistic)
    assert gender.loc[0, "cramers_v"] == pytest.approx(np.sqrt(statistic / 5))
    assert gender["caution"].all()
    assert cells.loc[cells["grouping"].eq("ahi_binary"), "observed"].tolist() == [2, 0, 2, 1]
    assert cells.loc[cells["grouping"].eq("ahi_binary"), "expected"].tolist() == pytest.approx([1.6, .4, 2.4, .6])
    empty, _ = run_gender_tests(frame.assign(GENDER=None))
    assert empty["p_raw"].isna().all()
    adjusted = adjust_bh(pd.DataFrame({"p_raw": [.04, .001, np.nan, .03]}))
    np.testing.assert_allclose(adjusted["p_fdr"], [.04, .003, np.nan, .04])
    assert pd.isna(adjusted.loc[2, "significant_fdr"])
    assert adjusted.loc[0, "significant_fdr"]


def test_plots_render_with_empty_groups_and_missing_values():
    frame = synthetic().assign(AGE=[20, 20, np.nan, np.nan, 44, 44], BMI=np.nan)
    gender, cells = run_gender_tests(frame.assign(GENDER=None))
    spearman = adjust_bh(run_continuous_tests(frame, ["BMI"])[2])
    figures = [
        plot_group_distribution(frame, "AGE", "years", "ahi_three_category"),
        plot_group_distribution(frame, "BMI", "kg/m²", "ahi_three_category"),
        plot_ahi_scatter(frame, "BMI", "kg/m²", spearman.iloc[0]),
        plot_gender(cells, adjust_bh(gender).iloc[0]),
    ]
    assert "discrete" in figures[0].axes[0].get_title()
    assert len(figures[0].axes[0].lines) == 4
    for figure in figures:
        figure.canvas.draw()
        plt.close(figure)
