"""Exploratory selection and logistic regression on the prior analytical export."""

import ast
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog, minimize
from scipy.special import expit
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix,
    roc_auc_score, roc_curve,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import statsmodels.api as sm

from src.features.patient_generation import json_read, read_table
from src.models.patient_info import extract_hypertension_status

COVARIATES = ("AGE", "BMI", "GENDER")
TARGET = "ahi_target"
CLASS_LABELS = ("AHI <15", "AHI ≥15")


def previous_configuration(notebook_path):
    """Read literal settings from notebook 07 without executing any cells."""
    notebook = json_read(Path(notebook_path))
    required = {"EXCLUDED_FEATURES", "MIN_COVERAGE_PCT"}
    settings = {}
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        for statement in ast.parse("".join(cell["source"])).body:
            if not isinstance(statement, ast.Assign):
                continue
            for target in statement.targets:
                if isinstance(target, ast.Name) and target.id in required:
                    if target.id in settings:
                        raise ValueError(f"Ambiguous previous configuration: {target.id}")
                    try:
                        settings[target.id] = ast.literal_eval(statement.value)
                    except ValueError as exc:
                        raise ValueError(f"Cannot recover previous setting: {target.id}") from exc
    if settings.keys() != required or settings["MIN_COVERAGE_PCT"] != 20.0:
        raise ValueError("Expected a recoverable prior exclusion list and a 20% coverage cutoff")
    if not isinstance(settings["EXCLUDED_FEATURES"], (list, tuple)) or not all(
        isinstance(name, str) for name in settings["EXCLUDED_FEATURES"]
    ):
        raise ValueError("Expected a literal list of excluded features")
    return settings


def load_model_inputs(analysis_path, definitions_path, notebook_path, log_path=None):
    """Verify the retained schema and available masking provenance."""
    settings = previous_configuration(notebook_path)
    definitions = json_read(Path(definitions_path))
    excluded = tuple(settings["EXCLUDED_FEATURES"])
    if not set(excluded) <= definitions.keys():
        raise ValueError("Prior notebook excludes features absent from the saved definitions")
    retained = tuple(name for name in definitions if name not in excluded)
    raw = read_table(Path(analysis_path)).set_index("patient_id", verify_integrity=True)
    if raw.index.isna().any() or (raw.index.str.strip() == "").any():
        raise ValueError("Invalid participant ID")
    if set(raw.columns) & definitions.keys() != set(retained):
        raise ValueError("Saved analysis columns disagree with notebook 07 exclusions. Re-export notebook 07.")
    if not raw.columns.is_unique or not retained:
        raise ValueError("Missing retained physiological candidates or duplicate columns")
    target = binary_ahi(raw["ahi"])
    if "ahi_binary" in raw:
        expected = target.map({0: "<15", 1: ">=15"}).astype("string").fillna("")
        actual = raw["ahi_binary"].astype("string").fillna("")
        if not actual.eq(expected).all():
            raise ValueError("Saved binary AHI labels disagree with the threshold of 15")
    log = read_table(Path(log_path)) if log_path is not None and Path(log_path).is_file() else None
    if log is not None:
        changed = log["changed"].astype(str).str.lower()
        if not changed.isin({"true", "false"}).all():
            raise ValueError("Invalid changed flag in the filtering log")
        log = log.loc[changed.eq("true")].copy()
        for row in log.itertuples():
            if row.patient_id not in raw.index or row.feature not in retained:
                raise ValueError("Filtering log disagrees with the retained export")
            if pd.notna(raw.at[row.patient_id, row.feature]) or pd.notna(row.new_value):
                raise ValueError(f"Previously masked value was restored: {row.patient_id}/{row.feature}")
            if row.rule == "low_coverage" and not 0 <= row.coverage_pct < settings["MIN_COVERAGE_PCT"]:
                raise ValueError("Coverage log disagrees with the prior 20% rule")
    return raw, retained, excluded, log


def binary_ahi(values):
    numeric = pd.to_numeric(values, errors="raise")
    observed = numeric.dropna()
    if not np.isfinite(observed).all() or observed.lt(0).any():
        raise ValueError("AHI must be finite and nonnegative")
    return numeric.ge(15).where(numeric.notna()).astype("Int64")


def complete_cases(frame, retained, log=None):
    required = [*retained, *COVARIATES, "ahi"]
    work = frame[required].copy()
    for column in [*retained, "AGE", "BMI", "ahi"]:
        work[column] = pd.to_numeric(work[column], errors="raise")
        if np.isinf(work[column]).any():
            raise ValueError(f"Infinite values in {column}")
    work["GENDER"] = work["GENDER"].astype("string").str.strip().replace("", pd.NA)
    work[TARGET] = binary_ahi(work["ahi"])
    origins = {} if log is None else log.set_index(["patient_id", "feature"])["rule"].to_dict()
    missing = work[required].isna()
    rows = [
        (key, column, origins.get((key, column),
                                  "preexisting_missing" if log is not None else "unknown_provenance"))
        for key, mask in missing.iterrows() for column in mask.index[mask]
    ]
    return (
        work.loc[~missing.any(axis=1)].copy(),
        pd.DataFrame(rows, columns=["patient_id", "missing_variable", "origin"]),
        class_counts(work[TARGET], "before"),
    )


def class_counts(target, cohort):
    counts = target.value_counts().reindex([0, 1], fill_value=0)
    if not counts.sum():
        percentages = [np.nan, np.nan]
    else:
        percentages = 100 * counts.to_numpy() / counts.sum()
    return pd.DataFrame({"cohort": cohort, "class": CLASS_LABELS, "n": counts.to_numpy(),
                         "pct": percentages, "missing_target_n": int(target.isna().sum())})


def gender_levels(frame, reference=None):
    levels = sorted(frame["GENDER"].unique())
    if not levels:
        raise ValueError("No observed gender levels")
    reference = levels[0] if reference is None else reference
    if reference not in levels:
        raise ValueError("Unknown GENDER reference category")
    return (reference, *(value for value in levels if value != reference))


@dataclass
class Design:
    """One fitted scaling and reference-coded categorical design."""

    physiological: tuple
    levels: tuple
    scaler: StandardScaler
    encoder: OneHotEncoder

    @property
    def numeric(self):
        return [*self.physiological, "AGE", "BMI"]

    @property
    def names(self):
        return ["Intercept", *self.numeric, *(f"GENDER[{level}]" for level in self.levels[1:])]

    @property
    def penalized(self):
        return np.array([False, *([True] * len(self.physiological)),
                         *([False] * (2 + len(self.levels) - 1))])

    def transform(self, frame):
        numbers = self.scaler.transform(frame[self.numeric])
        dummies = self.encoder.transform(frame[["GENDER"]])
        return np.column_stack([np.ones(len(frame)), numbers, dummies])


def fit_design(frame, physiological, levels):
    physiological, levels = tuple(physiological), tuple(levels)
    design = Design(physiological, levels, StandardScaler(),
                    OneHotEncoder(categories=[list(levels)], drop=[levels[0]], sparse_output=False))
    design.scaler.fit(frame[design.numeric])
    design.encoder.fit(frame[["GENDER"]])
    return design


def fit_partial_lasso(x, y, penalty, strength, *, kkt_tol=2e-5, maxiter=1500):
    """Minimize mean logistic loss plus lambda times the physiological L1 norm.

    L-BFGS-B fits positive/negative parts of penalized coefficients and leaves
    all other coefficients free. A KKT residual independently checks convergence.
    """
    y = np.asarray(y, dtype=float)
    if set(np.unique(y)) != {0, 1} or not np.isfinite(strength) or strength <= 0:
        raise ValueError("Partial LASSO requires both outcome classes and positive lambda")
    selected = np.flatnonzero(penalty)
    if len(penalty) != x.shape[1]:
        raise ValueError("Penalty mask must align with design columns")
    p = x.shape[1]

    def unpack(theta):
        beta = theta[:p].copy()
        beta[selected] -= theta[p:]
        return beta

    def loss(theta):
        beta = unpack(theta)
        logits = x @ beta
        gradient = x.T @ (expit(logits) - y) / len(y)
        value = np.mean(np.logaddexp(0, logits) - y * logits)
        value += strength * (theta[selected].sum() + theta[p:].sum())
        derivative = np.r_[gradient, -gradient[selected] + strength]
        derivative[selected] += strength
        return value, derivative

    initial = np.zeros(p + len(selected))
    initial[0] = np.log(y.mean() / (1 - y.mean()))
    bounds = [(0, None) if flag else (None, None) for flag in penalty] + [(0, None)] * len(selected)
    result = minimize(loss, initial, method="L-BFGS-B", jac=True, bounds=bounds,
                      options={"ftol": 1e-13, "gtol": 1e-8, "maxiter": maxiter})
    beta = unpack(result.x)
    grad = x.T @ (expit(x @ beta) - y) / len(y)
    residuals = np.abs(grad)
    residuals[selected] = np.where(
        np.abs(beta[selected]) > 1e-8,
        np.abs(grad[selected] + strength * np.sign(beta[selected])),
        np.maximum(np.abs(grad[selected]) - strength, 0),
    )
    residual = float(residuals.max())
    if not result.success or not np.isfinite(beta).all() or residual > kkt_tol:
        raise RuntimeError(f"LASSO did not converge: {result.message}; KKT residual={residual:.3g}")
    return beta


def tune_lasso(frame, physiological, levels, strengths, *, folds=5, seed=42):
    y = frame[TARGET].to_numpy(dtype=int)
    strengths = tuple(strengths)
    if folds < 2 or np.bincount(y, minlength=2).min() < folds:
        raise ValueError(f"Insufficient class counts for stratified {folds}-fold CV")
    if not strengths or len(set(strengths)) != len(strengths):
        raise ValueError("Provide unique candidate lambda values")
    splits = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    losses = {strength: [] for strength in strengths}
    for train, valid in splits.split(frame, y):
        design = fit_design(frame.iloc[train], physiological, levels)
        x_train = design.transform(frame.iloc[train])
        x_valid = design.transform(frame.iloc[valid])
        for strength in strengths:
            beta = fit_partial_lasso(x_train, y[train], design.penalized, strength)
            logits = x_valid @ beta
            losses[strength].append(float(np.mean(np.logaddexp(0, logits) - y[valid] * logits)))
    table = pd.DataFrame([
        {"lambda": strength, "mean_log_loss": np.mean(values), "sd_log_loss": np.std(values, ddof=1)}
        for strength, values in losses.items()
    ]).sort_values("lambda").reset_index(drop=True)
    row = table.sort_values(["mean_log_loss", "lambda"], ascending=[True, False]).iloc[0]
    strength = float(row["lambda"])
    return strength, table.assign(selected=table["lambda"].eq(strength))


def coefficient_table(design, beta, tolerance):
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("Use a positive finite coefficient tolerance")
    return pd.DataFrame({
        "feature": design.names, "category": np.where(
            design.penalized, "physiological", "demographic"
        ),
        "coefficient": beta, "absolute_coefficient": np.abs(beta), "exp_lasso_coefficient": np.exp(beta),
        "nonzero": np.abs(beta) > tolerance, "penalized": design.penalized,
    }).assign(category=lambda table: table["category"].mask(table["feature"].eq("Intercept"), "intercept"))


def summarize_bootstrap(coefficients, physiological, tolerance):
    matrix = np.asarray(coefficients).reshape(-1, len(physiological))
    records = []
    for name, values in zip(physiological, matrix.T):
        selected = np.abs(values) > tolerance
        count = selected.sum()
        records.append({
            "feature": name, "selection_frequency": selected.mean() if len(values) else np.nan,
            "median_coefficient": np.median(values) if len(values) else np.nan,
            "median_absolute_coefficient": np.median(np.abs(values)) if len(values) else np.nan,
            "positive_if_selected": np.sum(values > tolerance) / count if count else np.nan,
            "negative_if_selected": np.sum(values < -tolerance) / count if count else np.nan,
            "coefficient_sd": np.std(values, ddof=1) if len(values) > 1 else np.nan,
            "successful_fits": len(values),
        })
    return pd.DataFrame(records)


def bootstrap_selection(frame, physiological, levels, strength, *, iterations=300, seed=42, tolerance=1e-6):
    if iterations < 1:
        raise ValueError("At least one bootstrap iteration is required")
    rng = np.random.default_rng(seed)
    coefficients, attempts = [], []
    for index in range(iterations):
        sample = frame.iloc[rng.integers(len(frame), size=len(frame))]
        try:
            design = fit_design(sample, physiological, levels)
            beta = fit_partial_lasso(design.transform(sample), sample[TARGET], design.penalized, strength)
        except (ValueError, RuntimeError) as exc:
            attempts.append((index + 1, False, str(exc)))
        else:
            coefficients.append(beta[design.penalized])
            attempts.append((index + 1, True, ""))
    attempts = pd.DataFrame(attempts, columns=["iteration", "converged", "reason"])
    matrix = pd.DataFrame(coefficients, columns=physiological, index=attempts.index[attempts["converged"]])
    attempts = attempts.join(matrix.add_prefix("coefficient__"))
    return summarize_bootstrap(coefficients, physiological, tolerance), attempts


def select_features(coefficients, stability, *, top_n=3):
    if type(top_n) is not int or top_n < 0:
        raise ValueError("top_n must be a nonnegative integer")
    eligible = coefficients.loc[coefficients["penalized"] & coefficients["nonzero"]]
    ranking = eligible.merge(stability[["feature", "selection_frequency"]], on="feature", validate="one_to_one")
    if len(ranking) and ranking["selection_frequency"].isna().any():
        raise ValueError("No successful bootstrap fits for ranking")
    ranking = ranking.sort_values(
        ["selection_frequency", "absolute_coefficient", "feature"], ascending=[False, False, True]
    ).head(top_n)
    ranking.insert(0, "rank", np.arange(1, len(ranking) + 1))
    ranking["direction"] = np.where(ranking["coefficient"].gt(0), "higher odds", "lower odds")
    return ranking[["rank", "feature", "selection_frequency", "coefficient", "absolute_coefficient", "direction"]]


def odds_ratio_table(names, coefficients, errors, intervals, pvalues, reference):
    rows = []
    for name, beta, error, (low, high), p in zip(names, coefficients, errors, intervals, pvalues):
        categorical = name.startswith("GENDER[")
        units = (f"{name[7:-1]} vs {reference}" if categorical else
                 "baseline odds" if name == "Intercept" else "per +1 SD")
        odds, lower, upper = np.exp([beta, low, high])
        direction = "higher odds" if beta > 0 else "lower odds" if beta < 0 else "neutral"
        rows.append((name, beta, error, odds, lower, upper, p, direction, units))
    return pd.DataFrame(rows, columns=[
        "feature", "coefficient", "standard_error", "adjusted_or", "nominal_ci_low",
        "nominal_ci_high", "nominal_p", "direction", "interpretation",
    ])


def _separation(x, y):
    # A separating direction has nonnegative signed margins and at least one positive margin.
    signed = (2 * y - 1)[:, None] * x
    result = linprog(-signed.sum(axis=0), A_ub=-signed, b_ub=np.zeros(len(y)),
                     bounds=[(-1, 1)] * x.shape[1], method="highs")
    return bool(result.fun < -1e-7) if result.success else None


def fit_final_model(frame, physiological, levels):
    """Fit conventional maximum likelihood and suppress inference on invalid fits."""
    design = fit_design(frame, physiological, levels)
    x = design.transform(frame)
    y = frame[TARGET].to_numpy(dtype=int)
    rank = np.linalg.matrix_rank(x)
    separated = _separation(x, y)
    diagnostics = {
        "observations": len(y), "ahi_below_15": int((y == 0).sum()), "ahi_at_least_15": int(y.sum()),
        "estimated_parameters": x.shape[1], "events_per_parameter_including_intercept": y.sum() / x.shape[1],
        "design_rank": rank, "condition_number": np.linalg.cond(x),
        "separation_possible": separated, "converged": False, "gender_reference": levels[0],
        "large_coefficient_abs_gt_5": np.nan, "large_standard_error_gt_2": np.nan,
        "influential_cooks_gt_4_over_n": np.nan,
    }
    vif = []
    for i, name in enumerate(design.names[1:], 1):
        others = np.delete(x, i, axis=1)
        residual = x[:, i] - others @ np.linalg.lstsq(others, x[:, i], rcond=None)[0]
        total = np.sum((x[:, i] - x[:, i].mean()) ** 2)
        rss = np.sum(residual**2)
        vif.append((name, total / rss if total > 0 and rss > total * 1e-12 else np.inf))
    vif = pd.DataFrame(vif, columns=["feature", "vif"])
    diagnostics["maximum_vif"] = vif["vif"].max()
    inference = odds_ratio_table([], [], [], [], [], levels[0])
    influence = pd.DataFrame(columns=["patient_id", "cooks_distance", "leverage", "review_flag"])
    probabilities = None
    if rank < x.shape[1] or separated:
        diagnostics["status"] = "rank_deficient" if rank < x.shape[1] else "complete_or_quasi_separation"
    else:
        try:
            result = sm.Logit(y, x).fit(disp=False, maxiter=150)
            valid = result.mle_retvals.get("converged", False) and np.all(np.isfinite(result.bse))
            diagnostics["converged"] = bool(valid)
            diagnostics["status"] = "ok" if valid else "nonconverged_or_invalid_inference"
            if valid:
                inference = odds_ratio_table(
                    design.names, result.params, result.bse, result.conf_int(), result.pvalues, levels[0],
                )
                probabilities = result.predict(x)
                diagnostics["large_coefficient_abs_gt_5"] = int((np.abs(result.params) > 5).sum())
                diagnostics["large_standard_error_gt_2"] = int((result.bse > 2).sum())
                try:
                    examined = result.get_influence()
                    cooks = examined.cooks_distance[0]
                    influence = pd.DataFrame({
                        "patient_id": frame.index, "cooks_distance": cooks,
                        "leverage": examined.hat_matrix_diag, "review_flag": cooks > 4 / len(y),
                    }).sort_values("cooks_distance", ascending=False)
                    diagnostics["influential_cooks_gt_4_over_n"] = int(influence["review_flag"].sum())
                except (AttributeError, ValueError, np.linalg.LinAlgError) as exc:
                    diagnostics["influence_status"] = str(exc)
        except (ValueError, np.linalg.LinAlgError, sm.tools.sm_exceptions.PerfectSeparationError) as exc:
            diagnostics["status"] = str(exc)
    return inference, pd.DataFrame([diagnostics]), vif, influence, probabilities


def apparent_performance(target, probabilities, *, threshold=.50):
    if not 0 < threshold < 1:
        raise ValueError("The classification threshold must be between zero and one")
    y = target.to_numpy(dtype=int)
    predicted = (np.asarray(probabilities) >= threshold).astype(int)
    confusion = confusion_matrix(y, predicted, labels=[0, 1])
    tn, fp, fn, tp = confusion.ravel()
    precision = tp / (tp + fp) if tp + fp else 0.0
    sensitivity = tp / (tp + fn)
    specificity = tn / (tn + fp)
    metrics = pd.DataFrame([{
        "threshold": threshold, "accuracy": accuracy_score(y, predicted),
        "balanced_accuracy": balanced_accuracy_score(y, predicted),
        "precision_positive": precision, "sensitivity": sensitivity, "specificity": specificity,
        "f1_positive": 2 * tp / (2 * tp + fp + fn), "roc_auc": roc_auc_score(y, probabilities),
    }])
    report = pd.DataFrame(classification_report(
        y, predicted, labels=[0, 1], target_names=CLASS_LABELS, output_dict=True, zero_division=0,
    )).T.rename_axis("label").reset_index()
    report = report.loc[report["label"].ne("accuracy")]
    counts = pd.DataFrame(confusion, columns=CLASS_LABELS).assign(true_class=CLASS_LABELS)
    counts = counts[["true_class", *CLASS_LABELS]]
    predictions = pd.DataFrame({
        "patient_id": target.index, "true_ahi_class": y,
        "predicted_probability": probabilities, "predicted_class": predicted,
    })
    fpr, tpr, cutoffs = roc_curve(y, probabilities)
    roc = pd.DataFrame({"fpr": fpr, "tpr": tpr, "threshold": cutoffs})
    return metrics, report, counts, predictions, roc


HYPERTENSION_LEVELS = ("reported", "not_reported", "unknown")


def hypertension_summary(frame, physiological, participant_info_path):
    """Describe selected measurements in the modeling cohort, retaining unknown history."""
    info = pd.read_csv(participant_info_path, usecols=["SID", "MEDICAL_HISTORY"], dtype={"SID": str})
    info["SID"] = info["SID"].str.strip()
    if info["SID"].isna().any() or info["SID"].eq("").any():
        raise ValueError("Missing participant ID in hypertension source")
    info = info.set_index("SID", verify_integrity=True)
    result = frame[[*physiological, TARGET]].join(info, validate="one_to_one")
    result["hypertension_status"] = result.pop("MEDICAL_HISTORY").map(extract_hypertension_status)
    records = []
    for feature in physiological:
        for category in HYPERTENSION_LEVELS:
            values = result.loc[result["hypertension_status"].eq(category), feature].dropna()
            q25, q75 = values.quantile([.25, .75])
            records.append((feature, category, len(values), values.mean(), values.std(),
                            values.median(), q25, q75, q75 - q25))
    return result, pd.DataFrame(records, columns=[
        "feature", "hypertension_status", "n", "mean", "sd", "median", "q25", "q75", "iqr",
    ])
