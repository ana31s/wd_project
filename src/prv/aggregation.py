"""Patient-level PRV summaries and feature-matrix integration."""

from dataclasses import dataclass

import numpy as np
import pandas as pd


PRV_FEATURE_COLUMNS = (
    "bvp_prv_rmssd_median_ms",
    "bvp_prv_sdnn_median_ms",
)


@dataclass(frozen=True)
class PatientPRVAggregation:
    features: pd.DataFrame
    diagnostics: pd.DataFrame


class PRVPatientAggregator:
    """Pool valid PRV windows by participant without excluding outliers."""

    def aggregate(
        self,
        patient_ids: tuple[str, ...] | list[str],
        windows: pd.DataFrame,
        ppis: pd.DataFrame,
        peaks: pd.DataFrame,
    ) -> PatientPRVAggregation:
        identifiers = tuple(str(value) for value in patient_ids)
        if len(identifiers) != len(set(identifiers)):
            raise ValueError("patient_ids must be unique")
        for frame, name in ((windows, "windows"), (ppis, "ppis"), (peaks, "peaks")):
            if not frame.empty and "participant_id" not in frame:
                raise ValueError(f"{name} must contain participant_id")
        if not windows.empty and windows["window_id"].duplicated().any():
            raise ValueError("PRV window IDs must be unique")
        feature_rows = []
        diagnostic_rows = []
        for patient_id in identifiers:
            patient_windows = windows.loc[
                windows.get("participant_id", pd.Series(dtype=str)).astype(str)
                == patient_id
            ] if not windows.empty else windows
            eligible = patient_windows.loc[
                patient_windows.get("eligible", pd.Series(dtype=bool)).fillna(False)
            ] if not patient_windows.empty else patient_windows
            accepted = eligible.loc[
                eligible["window_accepted"].fillna(False).astype(bool)
            ] if not eligible.empty else eligible
            rejected_count = int(len(eligible) - len(accepted))
            accepted_count = int(len(accepted))
            rejected_percentage = (
                100.0 * rejected_count / len(eligible) if len(eligible) else np.nan
            )
            patient_ppis = ppis.loc[
                ppis["participant_id"].astype(str) == patient_id
            ] if not ppis.empty else ppis
            status_counts = (
                patient_ppis["quality_status"].value_counts()
                if not patient_ppis.empty else {}
            )
            total_ppis = int(len(patient_ppis))
            invalid_count = int(status_counts.get("invalid", 0))
            suspicious_count = int(status_counts.get("suspicious", 0))
            patient_peaks = peaks.loc[
                peaks["participant_id"].astype(str) == patient_id
            ] if not peaks.empty else peaks

            rmssd_values = (
                accepted["rmssd_ms"].dropna().to_numpy(dtype=float)
                if "rmssd_ms" in accepted else np.array([], dtype=float)
            )
            sdnn_values = (
                accepted["sdnn_ms"].dropna().to_numpy(dtype=float)
                if "sdnn_ms" in accepted else np.array([], dtype=float)
            )
            rmssd_reason = (
                None if len(rmssd_values) else self._unavailable_reason(
                    eligible, accepted, "rmssd_reason"
                )
            )
            sdnn_reason = (
                None if len(sdnn_values) else self._unavailable_reason(
                    eligible, accepted, "sdnn_reason"
                )
            )
            feature_rows.append({
                "patient_id": patient_id,
                "bvp_prv_rmssd_median_ms": (
                    float(np.median(rmssd_values)) if len(rmssd_values) else np.nan
                ),
                "bvp_prv_sdnn_median_ms": (
                    float(np.median(sdnn_values)) if len(sdnn_values) else np.nan
                ),
            })
            diagnostic_rows.append({
                "patient_id": patient_id,
                "eligible_prv_windows": int(len(eligible)),
                "accepted_prv_windows": accepted_count,
                "rejected_prv_windows": rejected_count,
                "rejected_prv_window_percentage": rejected_percentage,
                "detected_peaks": int(len(patient_peaks)),
                "detected_ppi": total_ppis,
                "invalid_ppi": invalid_count,
                "invalid_ppi_percentage": (
                    100.0 * invalid_count / total_ppis if total_ppis else np.nan
                ),
                "suspicious_ppi": suspicious_count,
                "suspicious_ppi_percentage": (
                    100.0 * suspicious_count / total_ppis if total_ppis else np.nan
                ),
                "rmssd_available_windows": int(len(rmssd_values)),
                "sdnn_available_windows": int(len(sdnn_values)),
                "rmssd_window_median_ms": (
                    float(np.median(rmssd_values)) if len(rmssd_values) else np.nan
                ),
                "rmssd_window_q25_ms": (
                    float(np.quantile(rmssd_values, 0.25)) if len(rmssd_values) else np.nan
                ),
                "rmssd_window_q75_ms": (
                    float(np.quantile(rmssd_values, 0.75)) if len(rmssd_values) else np.nan
                ),
                "sdnn_window_median_ms": (
                    float(np.median(sdnn_values)) if len(sdnn_values) else np.nan
                ),
                "sdnn_window_q25_ms": (
                    float(np.quantile(sdnn_values, 0.25)) if len(sdnn_values) else np.nan
                ),
                "sdnn_window_q75_ms": (
                    float(np.quantile(sdnn_values, 0.75)) if len(sdnn_values) else np.nan
                ),
                "rmssd_unavailable_reason": rmssd_reason,
                "sdnn_unavailable_reason": sdnn_reason,
            })
        features = pd.DataFrame(feature_rows, columns=["patient_id", *PRV_FEATURE_COLUMNS])
        diagnostics = pd.DataFrame(diagnostic_rows)
        return PatientPRVAggregation(features=features, diagnostics=diagnostics)

    @staticmethod
    def _unavailable_reason(
        eligible: pd.DataFrame,
        accepted: pd.DataFrame,
        reason_column: str,
    ) -> str:
        if eligible.empty:
            return "no_eligible_prv_windows"
        if accepted.empty:
            return "no_accepted_prv_windows"
        reasons = (
            accepted[reason_column].dropna().astype(str).unique().tolist()
            if reason_column in accepted else []
        )
        return ";".join(reasons) or "insufficient_feature_data"


def merge_prv_patient_features(
    patient_features: pd.DataFrame,
    prv_features: pd.DataFrame,
    *,
    patient_id_column: str = "patient_id",
) -> pd.DataFrame:
    """Left-join only the two PRV features, preserving one row per patient."""
    for frame, name in ((patient_features, "patient_features"), (prv_features, "prv_features")):
        if patient_id_column not in frame:
            raise ValueError(f"{name} must contain {patient_id_column!r}")
        if frame[patient_id_column].duplicated().any():
            raise ValueError(f"{name} contains duplicate participant rows")
    missing_features = set(PRV_FEATURE_COLUMNS).difference(prv_features.columns)
    if missing_features:
        raise ValueError(f"PRV table is missing features: {sorted(missing_features)}")
    if set(PRV_FEATURE_COLUMNS).intersection(patient_features.columns):
        raise ValueError("Patient feature matrix already contains PRV feature columns")
    return patient_features.merge(
        prv_features[[patient_id_column, *PRV_FEATURE_COLUMNS]],
        on=patient_id_column,
        how="left",
        validate="one_to_one",
        sort=False,
    )
