"""Prepare and analyze patient-level DREAMT associations with AHI."""

from pathlib import Path
from typing import Iterable, Mapping

import numpy as np
import pandas as pd
from scipy import stats

from src.features.patient_generation import json_read
from src.prv.aggregation import PRV_FEATURE_COLUMNS
from src.prv.pipeline import _atomic_write_dataframe
from src.pwa.analysis import PWA_FEATURE_COLUMNS
from src.quality.calibration import ahi_group_labels
from src.visualization.patient_exploration import load_generation

GROUPS = {"ahi_binary": ("<15", ">=15"), "ahi_three_category": ("<5", "5-<15", ">=15")}
DEMOGRAPHIC_UNITS = {"AGE": "years", "BMI": "kg/m²"}
METADATA = ["ahi", *GROUPS, "AGE", "GENDER", "BMI"]
LOG_COLUMNS = ["patient_id", "feature", "original_value", "new_value", "reason", "rule",
               "coverage_pct", "coverage_column", "changed"]


def load_association_inputs(generation_dir, participant_info_path):
    """Join verified saved tables with only the requested source demographics."""
    patients, qc, features = load_generation(generation_dir)
    demographics = pd.read_csv(participant_info_path, usecols=["SID", "AGE", "GENDER", "BMI"],
                               dtype={"SID": str, "GENDER": str})
    demographics["SID"] = demographics["SID"].str.strip()
    demographics["GENDER"] = demographics["GENDER"].str.strip().replace("", pd.NA)
    if demographics["SID"].isna().any() or demographics["SID"].eq("").any():
        raise ValueError("Participant metadata contains missing IDs")
    if patients.index.isna().any() or qc.index.isna().any():
        raise ValueError("Feature or QC table contains missing IDs")
    demographic_ids = demographics.set_index("SID", verify_integrity=True)
    if not patients.index.isin(demographic_ids.index).all():
        raise ValueError("Participant metadata is missing an ID from the feature table")
    source = patients[["ahi", *GROUPS, *features]].join(demographic_ids, validate="one_to_one")
    joined = source.join(qc, validate="one_to_one")
    definitions = json_read(Path(generation_dir) / "feature_definitions.json")
    return joined, definitions


def validate_ahi(frame):
    """Check saved labels against the prespecified AHI boundaries, including missing AHI."""
    pairs = [ahi_group_labels(value) for value in frame["ahi"]]
    calculated = pd.DataFrame(pairs, index=frame.index, columns=list(GROUPS))
    for name in GROUPS:
        actual = frame[name].astype("string").fillna("")
        expected = calculated[name].astype("string").fillna("")
        if not actual.eq(expected).all():
            raise ValueError(f"Saved {name} labels disagree with the prespecified AHI thresholds")


def coverage_column(feature, definition):
    if feature in PRV_FEATURE_COLUMNS:
        return "prv_analyzable_coverage_pct"
    if feature in PWA_FEATURE_COLUMNS:
        return "pwa_analyzable_coverage_pct"
    return f"{definition['signal'].lower()}_general_qc_accepted_pct"


def prepare_analysis(
    joined: pd.DataFrame, definitions: Mapping, *,
    excluded_features: Iterable[str] = ("bvp_prv_rmssd_median_ms",),
    minimum_coverage_pct: float = 20.0, missing_coverage: str = "flag",
    manual_invalid_values: Iterable[Mapping] = (),
):
    """Return a feature-only analysis table, audit log and per-feature QC summary."""
    if (not np.isfinite(minimum_coverage_pct) or not 0 <= minimum_coverage_pct <= 100
            or missing_coverage not in {"flag", "mask"}):
        raise ValueError("Coverage cutoff must be in [0, 100] and missing policy must be flag or mask")
    if joined.index.has_duplicates or joined.index.isna().any():
        raise ValueError("Analysis requires one row per participant ID")
    validate_ahi(joined)
    excluded = set(excluded_features)
    if not excluded <= definitions.keys():
        raise ValueError(f"Unknown excluded features: {sorted(excluded - definitions.keys())}")
    selected = [name for name in definitions if name not in excluded]
    analysis = joined[[*METADATA, *selected]].copy()
    for name in ["ahi", *DEMOGRAPHIC_UNITS, *selected]:
        numeric = pd.to_numeric(analysis[name], errors="raise")
        if np.isinf(numeric).any():
            raise ValueError(f"Nonfinite values in {name}")
        analysis[name] = numeric.astype(float)
    log = []
    audits = []
    for feature in selected:
        column = coverage_column(feature, definitions[feature])
        present = column in joined
        coverage = (pd.to_numeric(joined[column], errors="raise") if present
                    else pd.Series(np.nan, index=joined.index))
        if not coverage.dropna().between(0, 100 + 1e-8).all():
            raise ValueError(f"Invalid percentage in {column}")
        values = analysis[feature]
        has_value = values.notna()
        below = coverage.lt(minimum_coverage_pct)
        unavailable = coverage.isna()
        for mask, reason, rule, apply in (
            (below, "Coverage below configured cutoff", "low_coverage", True),
            (unavailable, "Missing coverage" if present else "Expected coverage column absent",
             "missing_coverage", missing_coverage == "mask"),
        ):
            for key in values.index[mask & has_value]:
                log.append((key, feature, values.at[key], np.nan if apply else values.at[key],
                            reason, rule, coverage.at[key], column, apply))
            if apply:
                analysis.loc[mask, feature] = np.nan
        audits.append({
            "feature": feature, "coverage_column": column, "coverage_column_present": present,
            "coverage_missing_n": int(unavailable.sum()), "coverage_below_cutoff_n": int(below.sum()),
            "missing_before_n": int(joined[feature].isna().sum()),
        })
    seen = set()
    for override in manual_invalid_values:
        key, feature, reason = (override[name] for name in ("patient_id", "feature", "reason"))
        if key not in analysis.index or feature not in definitions:
            raise ValueError(f"Unknown manual override participant or feature: {key}/{feature}")
        if feature not in selected:
            raise ValueError(f"Manual override requires an included feature: {feature}")
        if (key, feature) in seen or not isinstance(reason, str) or not reason.strip():
            raise ValueError("Manual overrides must be unique and have a nonempty reason")
        seen.add((key, feature))
        original = analysis.at[key, feature]
        log.append((key, feature, original, np.nan, reason, "manual", np.nan, None, pd.notna(original)))
        analysis.at[key, feature] = np.nan
    audit = pd.DataFrame(audits, columns=[
        "feature", "coverage_column", "coverage_column_present", "coverage_missing_n",
        "coverage_below_cutoff_n", "missing_before_n",
    ])
    audit["missing_after_n"] = [int(analysis[name].isna().sum()) for name in selected]
    analysis.index.name = "patient_id"
    return analysis, pd.DataFrame(log, columns=LOG_COLUMNS), audit


def group_descriptives(frame, features):
    rows = []
    for feature in features:
        for grouping, levels in GROUPS.items():
            for level in levels:
                values = frame.loc[frame[grouping].eq(level), feature].dropna()
                q25, q75 = values.quantile([.25, .75])
                rows.append((feature, grouping, level, len(values), values.mean(), values.median(),
                             values.std(), q25, q75, q75 - q25))
    return pd.DataFrame(rows, columns=[
        "feature", "grouping", "group", "n", "mean", "median", "std", "q25", "q75", "iqr",
    ])


def _group_result(frame, feature, grouping, minimum_group_n):
    groups = [frame.loc[frame[grouping].eq(level), feature].dropna()
              for level in GROUPS[grouping]]
    binary = grouping == "ahi_binary"
    result = {
        "feature": feature, "n": sum(map(len, groups)), "statistic": np.nan,
        "p_raw": np.nan, "rank_biserial" if binary else "epsilon_squared": np.nan, "status": "ok",
    }
    for index, (level, values) in enumerate(zip(GROUPS[grouping], groups), 1):
        result.update({f"group_{index}": level, f"n_{index}": len(values),
                       f"mean_{index}": values.mean(), f"median_{index}": values.median(),
                       f"iqr_{index}": values.quantile(.75) - values.quantile(.25)})
    if min(map(len, groups)) < minimum_group_n:
        result["status"] = "insufficient_group_size"
    elif pd.concat(groups).nunique() < 2:
        result["status"] = "constant_pooled_values"
    elif binary:
        # With the high-AHI sample first, a positive effect means higher ranks in that group.
        u, p = stats.mannwhitneyu(groups[1], groups[0], alternative="two-sided", method="asymptotic")
        result.update(statistic=u, p_raw=p, rank_biserial=2 * u / (len(groups[0]) * len(groups[1])) - 1)
    else:
        h, p = stats.kruskal(*groups)
        result.update(statistic=h, p_raw=p, epsilon_squared=h / (result["n"] - 1))
    return result


def paired_values(frame, feature):
    return frame[["ahi", feature]].dropna()


def run_continuous_tests(frame, features, *, minimum_group_n=2, minimum_pair_n=3):
    if minimum_group_n < 2 or minimum_pair_n < 3:
        raise ValueError("Use at least two observations per group and three Spearman pairs")
    mann, kruskal, spearman = [], [], []
    for feature in features:
        mann.append(_group_result(frame, feature, "ahi_binary", minimum_group_n))
        kruskal.append(_group_result(frame, feature, "ahi_three_category", minimum_group_n))
        pairs = paired_values(frame, feature)
        row = {"feature": feature, "n": len(pairs), "rho": np.nan, "p_raw": np.nan, "status": "ok"}
        if len(pairs) < minimum_pair_n:
            row["status"] = "insufficient_pairs"
        elif pairs.nunique().min() < 2:
            row["status"] = "constant_feature_or_ahi"
        else:
            row["rho"], row["p_raw"] = stats.spearmanr(pairs["ahi"], pairs[feature])
        spearman.append(row)
    return pd.DataFrame(mann), pd.DataFrame(kruskal), pd.DataFrame(spearman)


def run_gender_tests(frame):
    """Compute Pearson chi-square, expected counts and Cramér's V per grouping."""
    rows, cells = [], []
    for grouping, levels in GROUPS.items():
        pairs = frame[["GENDER", grouping]].dropna()
        observed = pd.crosstab(pairs["GENDER"], pairs[grouping]).reindex(columns=levels, fill_value=0)
        n = int(observed.to_numpy().sum())
        expected = np.full(observed.shape, np.nan)
        row = {"grouping": grouping, "n": n, "chi_square": np.nan, "dof": np.nan,
               "p_raw": np.nan, "cramers_v": np.nan, "expected_min": np.nan,
               "expected_cells_below_5": np.nan, "caution": True,
               "status": "insufficient_gender_or_ahi_categories"}
        if observed.shape[0] >= 2 and observed.sum(axis=0).gt(0).all():
            chi2, p, dof, expected = stats.chi2_contingency(observed, correction=False)
            sparse = int(np.sum(expected < 5))
            row.update(chi_square=chi2, dof=dof, p_raw=p,
                       cramers_v=np.sqrt(chi2 / (n * (min(observed.shape) - 1))),
                       expected_min=expected.min(), expected_cells_below_5=sparse,
                       caution=bool(sparse), status="small_expected_counts" if sparse else "ok")
        for row_index, gender in enumerate(observed.index):
            for column_index, level in enumerate(levels):
                cells.append((grouping, gender, level, observed.at[gender, level],
                              expected[row_index, column_index]))
        rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(cells, columns=[
        "grouping", "GENDER", "ahi_group", "observed", "expected",
    ])


def adjust_bh(table, *, alpha=.05):
    """Adjust only defined p-values within one prespecified family."""
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between zero and one")
    result = table.copy()
    raw = result["p_raw"].to_numpy(dtype=float)
    positions = np.flatnonzero(np.isfinite(raw))
    order = positions[np.argsort(raw[positions], kind="stable")]
    adjusted = np.full(len(raw), np.nan)
    if len(order):
        ranks = np.arange(1, len(order) + 1)
        adjusted[order] = np.minimum(1, np.minimum.accumulate((raw[order] * len(order) / ranks)[::-1])[::-1])
    result["p_fdr"] = adjusted
    result["significant_fdr"] = pd.array(
        [value <= alpha if np.isfinite(value) else pd.NA for value in adjusted], dtype="boolean",
    )
    return result


def combined_summary(mann, kruskal, spearman):
    frames = [
        frame.set_index("feature", verify_integrity=True)[columns].add_prefix(prefix)
        for frame, columns, prefix in [
            (mann, ["n", "n_1", "n_2", "p_raw", "p_fdr", "rank_biserial"], "mw_"),
            (kruskal, ["n", "n_1", "n_2", "n_3", "p_raw", "p_fdr", "epsilon_squared"], "kw_"),
            (spearman, ["n", "rho", "p_raw", "p_fdr"], "spearman_"),
        ]
    ]
    return pd.concat(frames, axis=1).sort_index().reset_index()


def export_associations(output_dir, tables):
    destination = Path(output_dir)
    for name, table in tables.items():
        _atomic_write_dataframe(destination / f"{name}.csv", table)
