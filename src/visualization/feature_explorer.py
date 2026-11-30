"""Collect, describe, and visualize existing Phase D feature results."""

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.visualization.plotting import validate_stages


STAGE_GROUP_COLORS = {
    "Wake": "#8c8c8c",
    "REM": "#f2a65a",
    "NREM": "#4d91c6",
}

INDIVIDUAL_COLORS = {
    "W": "#8c8c8c",
    "N1": "#90c9df",
    "N2": "#4d91c6",
    "N3": "#214478",
    "R": "#f2a65a",
}


def collect_window_features(
    window_features: pd.DataFrame,
    *,
    stages: Iterable[str] | None = None,
    signal_units: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """Convert existing window rows into a tidy data frame without recomputing features."""
    if not isinstance(window_features, pd.DataFrame):
        raise TypeError("window_features must be a pandas DataFrame")
    if window_features.empty:
        return pd.DataFrame(columns=[
            "patient_id", "window_id", "start_s", "end_s", "stage",
            "stage_group", "signal", "feature", "value", "unit",
            "valid_coverage", "accepted", "extractor_name", "status",
            "patient_contribution", "aggregation_level",
        ])
    selected = validate_stages(stages)
    frame = window_features.copy()
    if "stage" not in frame:
        raise ValueError("window_features has no stage column")
    frame = frame[
        frame["stage"].isin(selected) & frame["stage"].ne("Mixed")
    ].copy()
    id_columns = {"patient_id", "window_index", "window_start", "window_end"}
    missing = id_columns.difference(frame.columns)
    if missing:
        raise ValueError(f"window_features missing required columns: {sorted(missing)}")

    reserved = {
        "patient_id", "recording_id", "window_index", "window_start", "window_end",
        "window_duration_seconds", "stage", "stage_coverage", "stage_status",
        "window_accepted", "signal_status", "signal_rejection_reason",
        "signal_valid_samples", "signal_valid_sample_percentage",
        "sampling_policy", "quality_processing_history", "quality_metadata",
        "feature_settings", "extractor_name", "status", "stored_rows",
        "valid_grid_rows", "candidate_observations", "valid_observations",
        "valid_data_percentage", "reason", "parameters",
        "signal_name",
    }
    feature_columns = [
        column for column in frame.columns
        if column not in reserved and pd.api.types.is_numeric_dtype(frame[column])
    ]
    units = dict(signal_units or {})
    rows = []
    for _, row in frame.iterrows():
        stage = row["stage"]
        stage_group = (
            "Wake" if stage == "W"
            else "REM" if stage == "R"
            else "NREM" if stage in {"N1", "N2", "N3"}
            else str(stage)
        )
        signal = str(row["signal_name"])
        for feature in feature_columns:
            rows.append({
                "patient_id": row["patient_id"],
                "window_id": int(row["window_index"]),
                "start_s": float(row["window_start"]),
                "end_s": float(row["window_end"]),
                "stage": stage,
                "stage_group": stage_group,
                "signal": signal,
                "feature": feature,
                "value": row[feature],
                "unit": units.get(signal),
                "valid_coverage": (
                    row["valid_data_percentage"] / 100.0
                    if pd.notna(row.get("valid_data_percentage"))
                    else None
                ),
                "accepted": bool(row["window_accepted"]),
                "extractor_name": row.get("extractor_name"),
                "status": row.get("status"),
                "patient_contribution": False,
                "aggregation_level": "window",
            })
    return pd.DataFrame(rows)


def collect_patient_features(
    patient_features: pd.DataFrame,
    *,
    patient_id: str | None = None,
    stages: Iterable[str] | None = None,
    signal_units: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """Convert existing patient wide table to long format without averaging window rows."""
    if not isinstance(patient_features, pd.DataFrame):
        raise TypeError("patient_features must be a pandas DataFrame")
    if patient_features.empty:
        return pd.DataFrame(columns=[
            "patient_id", "signal", "feature", "stage", "stage_group",
            "value", "unit", "valid_coverage", "aggregation_level",
        ])
    units = dict(signal_units or {})
    stage_aliases = {
        "rem": "REM", "nrem": "NREM", "sleep": "Combined sleep",
        "n1": "N1", "n2": "N2", "n3": "N3", "r": "REM", "w": "Wake",
    }
    selected = set(validate_stages(stages))
    allowed_aliases = set()
    for stage in selected:
        allowed_aliases.update({
            "R": {"rem"},
            "W": {"w"},
            "N1": {"n1"},
            "N2": {"n2"},
            "N3": {"n3"},
        }.get(stage, set()))
    rows = []
    for _, row in patient_features.iterrows():
        if patient_id is not None and row.get("patient_id") != patient_id:
            continue
        for column in patient_features.columns:
            if not isinstance(column, str):
                continue
            parts = column.split("_")
            if len(parts) < 3:
                continue
            signal = parts[0]
            stage = parts[-1].lower()
            if allowed_aliases and stage not in allowed_aliases:
                continue
            feature = "_".join(parts[1:-1])
            if feature.startswith(("valid_", "candidate_")) or feature.endswith(
                ("count", "coverage_fraction", "duration_seconds")
            ):
                continue
            stage_group = stage_aliases.get(stage, stage)
            rows.append({
                "patient_id": row.get("patient_id"),
                "signal": signal,
                "feature": feature,
                "stage": stage,
                "stage_group": stage_group,
                "value": row[column],
                "unit": units.get(signal),
                "valid_coverage": None,
                "aggregation_level": "patient",
            })
    return pd.DataFrame(rows)


def describe_features(
    data: pd.DataFrame,
    *,
    grouping: str = "none",
) -> pd.DataFrame:
    """Describe existing long-format feature values without treating window counts as patients."""
    if grouping not in {"none", "stage", "grouped"}:
        raise ValueError("grouping must be 'none', 'stage', or 'grouped'")
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")
    required = {"signal", "feature", "value", "patient_id"}
    if data.empty:
        return pd.DataFrame(columns=[
            "signal", "feature", "group", "count", "missing_count",
            "missing_fraction", "mean", "std", "median", "min", "max",
            "q1", "q3", "iqr", "p05", "p95", "contributing_patients",
        ])
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Feature data missing required columns: {sorted(missing)}")

    group_columns = (
        ["stage"] if grouping == "stage"
        else ["stage_group"] if grouping == "grouped"
        else []
    )
    group_columns = ["signal", "feature", *group_columns]
    rows = []
    for keys, frame in data.groupby(group_columns, dropna=False, sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        values = pd.to_numeric(frame["value"], errors="coerce").to_numpy(dtype=float)
        finite = values[np.isfinite(values)]
        count = len(finite)
        missing_count = len(values) - count
        if count:
            mean = float(np.mean(finite))
            std = float(np.std(finite, ddof=1)) if count > 1 else 0.0
            median = float(np.median(finite))
            minimum = float(np.min(finite))
            maximum = float(np.max(finite))
            q1 = float(np.percentile(finite, 25))
            q3 = float(np.percentile(finite, 75))
            p05 = float(np.percentile(finite, 5))
            p95 = float(np.percentile(finite, 95))
        else:
            mean = std = median = minimum = maximum = q1 = q3 = p05 = p95 = np.nan
        result = dict(zip(group_columns, keys))
        rows.append({
            "signal": result["signal"],
            "feature": result["feature"],
            "group": (
                result[group_columns[-1]]
                if grouping != "none" else "All"
            ),
            "count": count,
            "missing_count": missing_count,
            "missing_fraction": missing_count / len(values) if len(values) else np.nan,
            "mean": mean,
            "std": std,
            "median": median,
            "min": minimum,
            "max": maximum,
            "q1": q1,
            "q3": q3,
            "iqr": q3 - q1 if count else np.nan,
            "p05": p05,
            "p95": p95,
            "contributing_patients": int(frame["patient_id"].nunique()),
        })
    return pd.DataFrame(rows)


def plot_feature_distribution(
    data: pd.DataFrame,
    *,
    signal: str,
    feature: str,
    stages: Iterable[str] | None = None,
    stage_mode: str = "grouped",
    bins: int = 30,
    density: bool = False,
    figsize: tuple[float, float] = (12, 5),
    show_summary: bool = True,
    title: str | None = None,
) -> tuple[Any, np.ndarray]:
    """Plot histogram and horizontal boxplot for existing feature values."""
    if stage_mode not in {"grouped", "individual", "combined"}:
        raise ValueError("stage_mode must be 'grouped', 'individual', or 'combined'")
    if bins < 1:
        raise ValueError("bins must be at least 1")
    import matplotlib.pyplot as plt

    selected = validate_stages(stages)
    frame = data[
        data["signal"].eq(signal)
        & data["feature"].eq(feature)
        & data["stage"].isin(selected)
    ].copy()
    frame["value"] = pd.to_numeric(frame["value"], errors="coerce")

    fig, axes = plt.subplots(1, 2, figsize=figsize)
    if stage_mode == "combined":
        groups = [("Combined", frame)]
    elif stage_mode == "individual":
        groups = [(stage, frame[frame["stage"].eq(stage)])
                   for stage in selected if stage in frame["stage"].values]
    else:
        group_names = list(dict.fromkeys(
            "Wake" if stage == "W"
            else "REM" if stage == "R"
            else "NREM" if stage in {"N1", "N2", "N3"}
            else str(stage)
            for stage in selected
        ))
        groups = [(group_name, frame[
            frame["stage"].map({
                "W": "Wake", "R": "REM",
                "N1": "NREM", "N2": "NREM", "N3": "NREM",
            }).eq(group_name)
        ]) for group_name in group_names]

    finite_groups = []
    all_values = []
    for name, group in groups:
        values = pd.to_numeric(group["value"], errors="coerce").to_numpy(dtype=float)
        finite = values[np.isfinite(values)]
        all_values.append(finite)
        if len(finite):
            finite_groups.append((name, finite))
    nonempty_values = [values for values in all_values if len(values)]
    if nonempty_values:
        pooled = np.concatenate(nonempty_values)
    else:
        pooled = np.array([], dtype=float)

    common_bins = bins
    if stage_mode != "combined" and len(finite_groups) > 1:
        if len(pooled):
            common_bins = np.histogram_bin_edges(pooled, bins=bins)
    elif len(pooled):
        common_bins = np.histogram_bin_edges(pooled, bins=bins)

    for name, values in finite_groups:
        if stage_mode == "combined":
            color = "#4d91c6"
        elif stage_mode == "individual":
            color = INDIVIDUAL_COLORS.get(name, "#4d91c6")
        else:
            color = STAGE_GROUP_COLORS.get(name, "#4d91c6")
        axes[0].hist(
            values, bins=common_bins, density=density,
            alpha=0.55, label=name, color=color,
        )
    axes[0].set_xlabel(feature)
    axes[0].set_ylabel("Density" if density else "Count")
    if finite_groups:
        axes[0].legend(fontsize="small")

    labels = []
    box_values = []
    box_colors = []
    for name, values in finite_groups:
        labels.append(name)
        box_values.append(values)
        if stage_mode == "combined":
            box_colors.append("#4d91c6")
        elif stage_mode == "individual":
            box_colors.append(INDIVIDUAL_COLORS.get(name, "#4d91c6"))
        else:
            box_colors.append(STAGE_GROUP_COLORS.get(name, "#4d91c6"))
    if box_values:
        axes[1].boxplot(
            box_values,
            orientation="horizontal",
            tick_labels=labels,
            patch_artist=True,
            showfliers=True,
        )
        for patch, color in zip(axes[1].artists, box_colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.55)
    else:
        axes[1].text(
            0.5, 0.5, "No nonmissing values",
            ha="center", va="center", transform=axes[1].transAxes,
        )
    axes[1].set_xlabel(feature)

    selected_text = ", ".join(selected)
    plot_title = title or f"{signal} {feature}"
    fig.suptitle(f"{plot_title} | stages: {selected_text}")
    if show_summary:
        nan_count = int(frame["value"].isna().sum())
        axes[0].text(
            0.98, 0.98,
            f"nonmissing={len(pooled)}; missing={nan_count}",
            transform=axes[0].transAxes,
            ha="right", va="top", fontsize="small",
        )
    fig.tight_layout()
    return fig, axes


def plot_feature_vs_coverage(
    data: pd.DataFrame,
    *,
    signal: str,
    feature: str,
    stages: Iterable[str] | None = None,
    stage_mode: str = "grouped",
    figsize: tuple[float, float] = (8, 5),
    title: str | None = None,
) -> tuple[Any, Any]:
    """Scatter feature values against existing window valid coverage."""
    if stage_mode not in {"grouped", "individual", "combined"}:
        raise ValueError("stage_mode must be 'grouped', 'individual', or 'combined'")
    import matplotlib.pyplot as plt
    selected = validate_stages(stages)
    frame = data[
        data["signal"].eq(signal)
        & data["feature"].eq(feature)
        & data["stage"].isin(selected)
    ].copy()
    fig, axis = plt.subplots(figsize=figsize)
    if stage_mode == "combined":
        coverage = pd.to_numeric(frame["valid_coverage"], errors="coerce")
        values = pd.to_numeric(frame["value"], errors="coerce")
        axis.scatter(coverage, values, alpha=0.7, color="#4d91c6")
    else:
        keys = (
            ["stage"] if stage_mode == "individual"
            else ["stage_group"]
        )
        for key, group in frame.groupby(keys, dropna=False):
            name = str(key)
            if stage_mode == "grouped":
                color = STAGE_GROUP_COLORS.get(name, "#4d91c6")
            else:
                color = INDIVIDUAL_COLORS.get(name, "#4d91c6")
            axis.scatter(
                pd.to_numeric(group["valid_coverage"], errors="coerce"),
                pd.to_numeric(group["value"], errors="coerce"),
                alpha=0.7,
                label=name,
                color=color,
            )
        axis.legend(fontsize="small")
    axis.set_xlabel("Valid coverage fraction")
    axis.set_ylabel(feature)
    axis.set_title(title or f"{signal} {feature} vs coverage | stages: {', '.join(selected)}")
    fig.tight_layout()
    return fig, axis


def plot_all_features(
    data: pd.DataFrame,
    *,
    signals: Iterable[str] | None = None,
    features: Iterable[str] | None = None,
    stages: Iterable[str] | None = None,
    stage_mode: str = "grouped",
    bins: int = 30,
    density: bool = False,
    figsize: tuple[float, float] = (12, 5),
    minimum_observations: int = 1,
    max_plots: int = 20,
    save_dir: str | Path | None = None,
    overwrite: bool = False,
    display: bool = False,
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    """Generate a bounded set of distribution plots and report generated/skipped metadata."""
    if minimum_observations < 1:
        raise ValueError("minimum_observations must be at least 1")
    if max_plots < 0:
        raise ValueError("max_plots must be nonnegative")
    selected = validate_stages(stages)
    target = Path(save_dir) if save_dir is not None else None
    if target is not None:
        target.mkdir(parents=True, exist_ok=True)
    available_signals = sorted(set(data["signal"]))
    available_features = sorted(set(data["feature"]))
    selected_signals = (
        available_signals if signals is None
        else [name for name in available_signals if name in set(signals)]
    )
    selected_features = (
        available_features if features is None
        else [name for name in available_features if name in set(features)]
    )
    import matplotlib.pyplot as plt

    generated = []
    skipped = []
    for signal_name in selected_signals:
        for feature_name in selected_features:
            if len(generated) >= max_plots:
                break
            frame = data[
                data["signal"].eq(signal_name)
                & data["feature"].eq(feature_name)
                & data["stage"].isin(selected)
            ]
            values = pd.to_numeric(frame["value"], errors="coerce")
            count = int(np.isfinite(values).sum())
            if count < minimum_observations:
                skipped.append({
                    "signal": signal_name,
                    "feature": feature_name,
                    "reason": "below_minimum_observations",
                    "count": count,
                })
                continue
            fig, _ = plot_feature_distribution(
                data,
                signal=signal_name,
                feature=feature_name,
                stages=selected,
                stage_mode=stage_mode,
                bins=bins,
                density=density,
                figsize=figsize,
            )
            path = None
            if target is not None:
                filename = (
                    f"{signal_name}_{feature_name}_{stage_mode}.png"
                    .replace("/", "_").replace(" ", "_")
                )
                path = target / filename
                if path.exists() and not overwrite:
                    skipped.append({
                        "signal": signal_name,
                        "feature": feature_name,
                        "reason": "file_exists",
                        "count": count,
                    })
                    plt.close(fig)
                    continue
                fig.savefig(path)
            generated.append({
                "signal": signal_name,
                "feature": feature_name,
                "stage_mode": stage_mode,
                "stages": list(selected),
                "count": count,
                "path": str(path) if path is not None else None,
            })
            if not display:
                plt.close(fig)
    skipped.extend({
        "signal": signal,
        "feature": feature,
        "reason": "plot_limit_reached",
        "count": int(pd.to_numeric(data[
            data["signal"].eq(signal)
            & data["feature"].eq(feature)
            & data["stage"].isin(selected)
        ]["value"], errors="coerce").count()),
    } for signal in selected_signals for feature in selected_features
        if len(generated) >= max_plots
        and not any(item["signal"] == signal and item["feature"] == feature
                     for item in generated))
    return generated, pd.DataFrame(skipped)
