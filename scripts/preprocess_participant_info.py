"""Prepare participant-level AHI categories and documented depression history."""

from pathlib import Path
from math import isfinite
from numbers import Real
import re

import pandas as pd

from src.models.patient_info import extract_hypertension_status


DEFAULT_FILE = Path(__file__).resolve().parents[1] / "data" / "participant_info.csv"
AHI_CATEGORIES = ["<5", "5–<15", "≥15"]
DEFAULT_BINARY_AHI_THRESHOLD = 15.0

DEPRESSION = re.compile(
    r"\b(?:depression|depressive\s+(?:disorders?|episodes?)|"
    r"mdd|dysthymia)\b"
)
NEGATED_DEPRESSION = re.compile(
    r"\b(?:no|denies|without|negative for|no evidence of)\s+"
    r"(?:(?:a\s+)?(?:personal\s+)?history of\s+)?"
    r"(?:\w+\s+){0,3}$"
)
NON_PERSONAL_HISTORY = re.compile(
    r"\b(?:family history of|family hx of|fhx of|screening for)\b"
)
UNKNOWN_HISTORY = {"", "na", "n a", "nan", "unknown", "missing",
                   "not available", "not recorded", "not documented"}


def _depression_history(history: str) -> int | None:
    if pd.isna(history):
        return None

    entries = [
        re.sub(r"[^\w]+", " ", entry.casefold()).strip()
        for entry in re.split(r"[,;]", history)
    ]
    for entry in entries:
        if NON_PERSONAL_HISTORY.search(entry):
            continue
        for match in DEPRESSION.finditer(entry):
            if not NEGATED_DEPRESSION.search(entry[:match.start()]):
                return 1

    if any(entry in UNKNOWN_HISTORY - {""} for entry in entries) or not any(entries):
        return None
    return 0


def preprocess_participant_info(
    csv_path: str | Path = DEFAULT_FILE,
    *,
    binary_ahi_threshold: float = DEFAULT_BINARY_AHI_THRESHOLD,
) -> pd.DataFrame:
    """Read participant metadata and return AHI and history-derived columns.

    AHI_category is ordered: <5, 5–<15, ≥15 events/hour. Invalid or
    missing AHI values have no category. binary_AHI_category uses the
    configurable threshold and is also missing when AHI is unavailable.

    depression_history is a nullable integer: 1 for documented personal
    depression, 0 for a recorded history without a qualifying mention,
    and NA when history is unavailable. A literal 'None' means no
    conditions were listed.

    hypertension_status distinguishes reported, not-reported, and unknown
    statuses. Missing medical history is not interpreted as absence.
    The source CSV is only read.
    """
    if (
        isinstance(binary_ahi_threshold, bool)
        or not isinstance(binary_ahi_threshold, Real)
        or not isfinite(binary_ahi_threshold)
        or binary_ahi_threshold < 0
    ):
        raise ValueError("binary_ahi_threshold must be finite and nonnegative")
    participants = pd.read_csv(
        csv_path,
        keep_default_na=False,
        na_values=["", "NA", "N/A", "NaN", "nan"],
    ).replace(r"^\s*$", pd.NA, regex=True)

    required_columns = {"AHI", "MEDICAL_HISTORY"}
    missing_columns = required_columns.difference(participants.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing_columns))}")

    ahi = pd.to_numeric(participants["AHI"], errors="coerce")
    participants["AHI_category"] = pd.cut(
        ahi.where(ahi.ge(0) & ahi.lt(float("inf"))),
        bins=[0, 5, 15, float("inf")],
        labels=AHI_CATEGORIES,
        right=False,
    )
    participants["binary_AHI_category"] = pd.Series(
        pd.NA, index=participants.index, dtype="string"
    )
    valid_ahi = ahi.where(ahi.ge(0) & ahi.lt(float("inf")))
    participants.loc[
        valid_ahi.notna() & valid_ahi.lt(binary_ahi_threshold),
        "binary_AHI_category",
    ] = f"<{binary_ahi_threshold:g}"
    participants.loc[
        valid_ahi.notna() & valid_ahi.ge(binary_ahi_threshold),
        "binary_AHI_category",
    ] = f">={binary_ahi_threshold:g}"
    participants["depression_history"] = (
        participants["MEDICAL_HISTORY"].map(_depression_history).astype("Int8")
    )
    participants["hypertension_status"] = participants["MEDICAL_HISTORY"].map(
        extract_hypertension_status
    )
    return participants
