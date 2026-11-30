"""Synthetic coverage, optimization, inference and diagnostics tests."""

import json

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from src.analysis.regression import (
    TARGET, apparent_performance, binary_ahi, coefficient_table, complete_cases,
    fit_design, fit_final_model, fit_partial_lasso, gender_levels, hypertension_summary,
    load_model_inputs, odds_ratio_table, select_features, summarize_bootstrap, tune_lasso,
)


def test_prior_feature_recovery_and_complete_cases_preserve_mask(tmp_path):
    prior = tmp_path / "notebook.ipynb"
    prior.write_text(json.dumps({"cells": [{"cell_type": "code", "source": [
        'EXCLUDED_FEATURES = ["excluded"]\n', "MIN_COVERAGE_PCT = 20.0",
    ]}]}))
    definitions = tmp_path / "definitions.json"
    definitions.write_text('{"kept":{},"excluded":{}}')
    analysis = tmp_path / "analysis.csv"
    frame = pd.DataFrame({
        "patient_id": ["a", "b", "c"], "kept": [1, np.nan, 3],
        "ahi": [14.9, 0, 15], "ahi_binary": ["<15", "<15", ">=15"],
        "ahi_three_category": ["5-<15", "<5", ">=15"],
        "AGE": [70, 50, 40], "BMI": [20, 30, 40], "GENDER": ["F", "M", "M"],
        "other_missing_metadata": np.nan,
    })
    frame.to_csv(analysis, index=False)
    log = tmp_path / "log.csv"
    pd.DataFrame([{
        "patient_id": "b", "feature": "kept", "changed": True, "new_value": np.nan,
        "rule": "low_coverage", "coverage_pct": 19.0,
    }]).to_csv(log, index=False)
    raw, kept, excluded, provenance = load_model_inputs(analysis, definitions, prior, log)
    assert kept == ("kept",) and excluded == ("excluded",)
    cases, reasons, _ = complete_cases(raw.assign(excluded=np.nan), kept, provenance)
    assert cases.index.tolist() == ["a", "c"]
    assert cases[TARGET].tolist() == [0, 1]
    assert reasons.iloc[0].to_dict() == {
        "patient_id": "b", "missing_variable": "kept", "origin": "low_coverage",
    }
    restored = frame.assign(kept=[1, 2, 3])
    restored.to_csv(analysis, index=False)
    with pytest.raises(ValueError, match="restored"):
        load_model_inputs(analysis, definitions, prior, log)
    frame.assign(excluded=np.nan).to_csv(analysis, index=False)
    with pytest.raises(ValueError, match="exclusions"):
        load_model_inputs(analysis, definitions, prior, log)
    assert binary_ahi(pd.Series([14.99, 15, 15.01, None])).tolist() == [0, 1, 1, pd.NA]


def synthetic():
    rng = np.random.default_rng(530)
    frame = pd.DataFrame({
        "phys": rng.normal(size=250), "AGE": rng.normal(size=250),
        "BMI": rng.normal(size=250), "GENDER": np.tile(["F", "M"], 125),
    })
    lp = 1.9 * frame.phys + 1.1 * frame.AGE + .3 * frame.BMI + .6 * frame.GENDER.eq("M")
    return frame.assign(ahi_target=rng.binomial(1, expit(lp)))


def test_design_and_partial_penalty_are_correct():
    frame = synthetic()
    levels = gender_levels(frame)
    design = fit_design(frame, ("phys",), levels)
    x = design.transform(frame)
    np.testing.assert_allclose(x[:, 1:4].mean(axis=0), 0, atol=1e-10)
    np.testing.assert_allclose(x[:, 1:4].std(axis=0), 1)
    np.testing.assert_array_equal(x[:, -1], frame["GENDER"].eq("M"))
    assert design.names == ["Intercept", "phys", "AGE", "BMI", "GENDER[M]"]
    assert design.penalized.tolist() == [False, True, False, False, False]
    beta = fit_partial_lasso(x, frame[TARGET], design.penalized, 1.0)
    assert beta[1] == pytest.approx(0, abs=1e-8)
    assert abs(beta[2]) > .1
    gradient = x.T @ (expit(x @ beta) - frame[TARGET]) / len(frame)
    assert np.max(np.abs(gradient[~design.penalized])) < 2e-5
    beta = fit_partial_lasso(x, frame[TARGET], design.penalized, .001)
    assert beta[1] > .5
    assert coefficient_table(design, [0, 1e-7, .2, -.1, .3], 1e-6)["nonzero"].tolist() == [
        False, False, True, True, True,
    ]
    strength, scores = tune_lasso(frame, ("phys",), levels, [.001, 1.0], folds=3)
    assert strength == .001 and scores["selected"].sum() == 1


def test_bootstrap_frequency_ranking_and_failed_fits(monkeypatch):
    import src.analysis.regression as regression

    summary = summarize_bootstrap([[1, 0], [0, 1], [-2, 0]], ("a", "b"), 1e-6)
    assert summary["selection_frequency"].tolist() == pytest.approx([2 / 3, 1 / 3])
    assert summary.iloc[0]["positive_if_selected"] == .5
    coefficients = pd.DataFrame({
        "feature": ["a", "b", "AGE"], "penalized": [True, True, False],
        "nonzero": [True, False, True], "coefficient": [1, 0, 1], "absolute_coefficient": [1, 0, 1],
    })
    assert select_features(coefficients, summary)["feature"].tolist() == ["a"]
    frame = synthetic()
    numbers = iter([RuntimeError("synthetic failure"), np.array([0, 2, 0, 0, 0])])

    def fit(*args):
        result = next(numbers)
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(regression, "fit_partial_lasso", fit)
    stable, attempts = regression.bootstrap_selection(frame, ("phys",), gender_levels(frame),
                                                      .05, iterations=2)
    assert attempts["converged"].tolist() == [False, True]
    assert pd.isna(attempts.iloc[0]["coefficient__phys"])
    assert stable.iloc[0]["selection_frequency"] == 1


def test_adjusted_estimates_and_apparent_metrics():
    frame = synthetic()
    result, diag, vif, _, probability = fit_final_model(frame, ["phys"], gender_levels(frame))
    assert diag.iloc[0]["converged"] and diag.iloc[0]["design_rank"] == 5
    assert len(vif) == 4 and len(probability) == len(frame)
    physiological = result.set_index("feature").loc["phys"]
    beta = physiological["coefficient"]
    error = physiological["standard_error"]
    assert physiological["adjusted_or"] == pytest.approx(np.exp(beta))
    assert physiological["nominal_ci_low"] == pytest.approx(np.exp(beta - 1.96 * error), rel=1e-5)
    odds = odds_ratio_table(["GENDER[M]"], [0], [1], [(-1, 1)], [.2], "F").iloc[0]
    assert odds["interpretation"] == "M vs F" and odds["adjusted_or"] == 1
    separated = frame.assign(ahi_target=frame.phys.gt(0).astype(int))
    result, diagnostics, *rest = fit_final_model(separated, ["phys"], gender_levels(frame))
    assert result.empty and diagnostics.loc[0, "separation_possible"] and rest[-1] is None

    target = pd.Series([0, 0, 0, 1, 1])
    performance, report, cm, _, _ = apparent_performance(target, [.2, .4, .8, .3, .9])
    assert cm.iloc[:, 1:].to_numpy().tolist() == [[2, 1], [1, 1]]
    row = performance.iloc[0]
    assert row["roc_auc"] == pytest.approx(4 / 6)
    assert row["precision_positive"] == .5 and row["sensitivity"] == .5
    assert row["specificity"] == pytest.approx(2 / 3)
    assert row["balanced_accuracy"] == pytest.approx((.5 + 2 / 3) / 2)
    assert {"macro avg", "weighted avg"} <= set(report["label"])


def test_hypertension_keeps_unknown_and_plots_both_views(tmp_path):
    import matplotlib.pyplot as plt
    from src.analysis.regression_plots import plot_hypertension

    metadata = tmp_path / "participants.csv"
    metadata.write_text("SID,MEDICAL_HISTORY\na,hypertension\nb,none\nc,\n")
    frame = pd.DataFrame({"phys": [1, 2, 3], TARGET: [0, 1, 0]}, index=["a", "b", "c"])
    history, table = hypertension_summary(frame, ["phys"], metadata)
    assert table["n"].tolist() == [1, 1, 1]
    assert history.loc["c", "hypertension_status"] == "unknown"
    for strata in (False, True):
        figure = plot_hypertension(history, "phys", "bpm", by_ahi=strata)
        figure.canvas.draw()
        plt.close(figure)


def test_selection_allows_five_and_caps_at_nonzero_candidates():
    features = list("abcdef")
    coefficients = pd.DataFrame({
        "feature": features, "penalized": True, "nonzero": [True] * 5 + [False],
        "coefficient": [5, 4, 3, 2, 1, 0], "absolute_coefficient": [5, 4, 3, 2, 1, 0],
    })
    stability = pd.DataFrame({"feature": features, "selection_frequency": [.5] * 6})
    assert select_features(coefficients, stability, top_n=5)["feature"].tolist() == features[:5]
    assert len(select_features(coefficients, stability, top_n=10)) == 5
