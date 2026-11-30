"""Descriptive exploration of exported patient features and coverage."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.features.patient_generation import SIGNALS, json_read, json_write, read_table

GROUPS = {"ahi_binary": ("<15", ">=15"), "ahi_three_category": ("<5", "5-<15", ">=15"),
          "hypertension_status": ("reported", "not_reported", "unknown")}


def load_generation(directory):
    """Open a complete generation and verify the file hashes recorded at export."""
    from src.quality.calibration import file_sha256

    root = Path(directory)
    manifest = json_read(root / "generation_manifest.json")
    for name, digest in manifest["outputs"].items():
        if file_sha256(root / name) != digest:
            raise ValueError(f"Generated file differs from its manifest: {name}")
    patients = read_table(root / "patient_features.csv").set_index("patient_id", verify_integrity=True)
    qc = read_table(root / "patient_qc_summary.csv").set_index("patient_id", verify_integrity=True)
    if set(qc.index) != set(patients.index):
        raise ValueError("Feature and QC tables contain different participant IDs")
    features = list(json_read(root / "feature_definitions.json"))
    patients[features] = patients[features].apply(pd.to_numeric, errors="raise")
    return patients, qc.reindex(patients.index), features


def missingness(patients, features, group=None):
    missing = patients[features].isna()
    if group is None:
        return pd.DataFrame({"missing_count": missing.sum(), "missing_pct": missing.mean() * 100})
    by_group = missing.groupby(patients[group].fillna("missing"), sort=False)
    return ((by_group.sum().stack().rename("missing_count").to_frame())
            .join((by_group.mean() * 100).stack().rename("missing_pct"))
            .rename_axis([group, "feature"]))


def describe_patient_features(patients, features):
    values = patients[features]
    description = values.describe().T
    description["median"] = values.median()
    description["iqr"] = values.quantile(.75) - values.quantile(.25)
    return description.drop(columns="50%")


def outlier_table(patients, qc, features, *, multiplier=1.5):
    if not np.isfinite(multiplier) or multiplier < 0:
        raise ValueError("Use a nonnegative finite IQR multiplier")
    values = patients[features]
    q1, q3 = values.quantile(.25), values.quantile(.75)
    iqr = q3 - q1
    low, high = q1 - multiplier * iqr, q3 + multiplier * iqr
    flagged = (values.lt(low) | values.gt(high)) & values.count().ge(4)
    records = []
    for feature, participant_flags in flagged.items():
        prefix = feature.split("_", 1)[0]
        if feature.startswith("bvp_prv"):
            accepted, coverage = "prv_accepted_windows", "prv_analyzable_coverage_pct"
        elif feature.startswith("bvp_pwa"):
            accepted, coverage = "pwa_valid_amplitudes", "pwa_analyzable_coverage_pct"
        else:
            accepted, coverage = f"{prefix}_general_qc_accepted_windows", f"{prefix}_general_qc_accepted_pct"
        for patient_id in participant_flags[participant_flags].index:
            records.append({
                "patient_id": patient_id, "feature": feature, "value": values.at[patient_id, feature],
                "criterion": f"outside {multiplier:g} × IQR fences",
                "lower_fence": low[feature], "upper_fence": high[feature],
                "qc_count_metric": accepted, "qc_count": qc.loc[patient_id].get(accepted, np.nan),
                "qc_coverage_metric": coverage, "qc_coverage_pct": qc.loc[patient_id].get(coverage, np.nan),
            })
    return pd.DataFrame(records, columns=[
        "patient_id", "feature", "value", "criterion", "lower_fence", "upper_fence",
        "qc_count_metric", "qc_count", "qc_coverage_metric", "qc_coverage_pct",
    ])


def pairwise_spearman(patients, features, *, threshold=.85):
    if not 0 <= threshold <= 1:
        raise ValueError("Use a correlation threshold between zero and one")
    values = patients[features]
    transform = values.notna().astype(int)
    counts = transform.T @ transform
    correlation = values.corr(method="spearman", min_periods=3)
    pairs = pd.DataFrame([
        (feature, other, correlation.at[feature, other], counts.at[feature, other])
        for i, feature in enumerate(features) for other in features[i + 1:]
    ], columns=["feature", "other_feature", "spearman_rho", "pairwise_n"])
    strong = pairs.loc[pairs["spearman_rho"].abs().ge(threshold)]
    return correlation, pairs, strong.sort_values("spearman_rho", key=lambda col: col.abs(), ascending=False)


def plot_matrix(matrix, *, missing=False):
    if missing:
        fig, axis = plt.subplots(figsize=(12, 5), layout="constrained")
        image = axis.imshow(matrix, aspect="auto", cmap="Greys", vmin=0, vmax=1, interpolation="nearest")
        axis.set_ylabel("Participants")
        bar = fig.colorbar(image, ax=axis, ticks=[0, 1])
        bar.ax.set_yticklabels(["Available", "Missing"])
    else:
        fig, axis = plt.subplots(figsize=(11, 9), layout="constrained")
        image = axis.imshow(matrix, cmap="RdBu_r", vmin=-1, vmax=1)
        axis.set_yticks(range(len(matrix.index)), matrix.index)
        fig.colorbar(image, ax=axis, label="Spearman ρ")
    axis.set_xticks(range(len(matrix.columns)), matrix.columns, rotation=55, ha="right")
    return fig


def plot_distribution(values, name):
    fig, (histogram, box) = plt.subplots(1, 2, figsize=(9, 3), layout="constrained")
    available = values.dropna()
    if len(available):
        histogram.hist(available, bins="auto")
        box.boxplot(available)
        box.set_xticks([1], [name])
    else:
        for axis in (histogram, box):
            axis.text(.5, .5, "No available values", ha="center", transform=axis.transAxes)
    histogram.set(xlabel=name, ylabel="Participants", title=f"Available n={len(available)}")
    return fig


def coverage_panels(qc, patients, *, group=None):
    families = {
        "30-second window acceptance (%)": [f"{signal.lower()}_general_qc_accepted_pct" for signal in SIGNALS],
        "PRV acceptance and coverage (%)": ["prv_qc_accepted_pct", "prv_analyzable_coverage_pct"],
        "PWA amplitude validity and coverage (%)": ["pwa_valid_amplitude_pct", "pwa_analyzable_coverage_pct"],
        "Eligible and analyzable duration (hours)": [
            "eligible_stage_duration_s", "prv_accepted_duration_s", "pwa_analyzable_duration_s",
            *[f"{signal.lower()}_general_qc_valid_sample_duration_s" for signal in SIGNALS],
        ],
        "Accepted 30-second windows": [f"{signal.lower()}_general_qc_accepted_windows" for signal in SIGNALS],
    }
    for title, metrics in families.items():
        selected = qc.reindex(columns=metrics)
        if title.endswith("(hours)"):
            selected = selected / 3600
        groups = (("All", pd.Series(True, index=qc.index)),) if group is None else tuple(
            (name, patients[group].eq(name)) for name in (
                GROUPS[group] if group == "hypertension_status"
                else patients[group].dropna().sort_values().unique()
            )
        )
        if not groups:
            continue
        figure, axes = plt.subplots(1, len(groups), squeeze=False, sharey=True,
                                    figsize=(max(8, len(groups) * 5), 4), layout="constrained")
        for axis, (name, mask) in zip(axes[0], groups):
            for index, metric in enumerate(metrics, 1):
                values = selected.loc[mask, metric].dropna()
                if len(values):
                    axis.boxplot([values], positions=[index], manage_ticks=False)
            axis.set_title(name)
            labels = [metric.replace("_general_qc_", " ").replace("_", " ") for metric in metrics]
            axis.set_xticks(range(1, len(metrics) + 1), labels, rotation=45, ha="right", fontsize=8)
            axis.set_xlim(.5, len(metrics) + .5)
        figure.suptitle(title)
        yield figure


def validation_summary(patients, qc, features, strong, outliers, *, missing_pct=30, coverage_pct=30):
    missing = missingness(patients, features)
    coverage = qc.filter(regex=r"(_analyzable_coverage_pct|_general_qc_accepted_pct)$")
    warnings = (coverage.lt(coverage_pct) | coverage.isna()).sum()
    variability = patients[features].nunique()
    return {
        "participants": len(patients),
        "complete_feature_rows": int(patients[features].notna().all(axis=1).sum()),
        "missingness": missing,
        "high_missingness": missing.loc[missing["missing_pct"].ge(missing_pct)],
        "constant_observed_features": variability.index[variability.eq(1)].tolist(),
        "strong_correlations": strong,
        "coverage_warnings": warnings[warnings.gt(0)],
        "potential_outliers": outliers,
    }


def save_validation_report(report, destination, *, overwrite=False):
    """Write a local JSON version of the descriptive validation summary."""
    destination = Path(destination)
    if destination.exists() and not overwrite:
        raise FileExistsError(f"Validation report already exists: {destination}")
    sections = {}
    for name, value in report.items():
        if isinstance(value, (pd.DataFrame, pd.Series)):
            sections[name] = json.loads(value.to_json(orient="split"))
        else:
            sections[name] = value
    json_write(destination, sections)
