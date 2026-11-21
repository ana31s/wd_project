"""Flag documented snoring or snorting in DREAMT participant metadata."""

from pathlib import Path
import re

import pandas as pd

from .preprocess_participant_info import (
    DEFAULT_FILE,
    NEGATED_DEPRESSION as NEGATED_MENTION,
    NON_PERSONAL_HISTORY,
    UNKNOWN_HISTORY,
    preprocess_participant_info,
)


SNORING = re.compile(r"\bsnor(?:e[sd]?|ing)\b")
SNORING_OR_SNORTING = re.compile(r"\bsnor(?:e[sd]?|ing|t(?:s|ed|ing)?)\b")


def _snoring_history(history: str, pattern: re.Pattern[str]) -> int | None:
    if pd.isna(history):
        return None

    entries = [
        re.sub(r"[^\w]+", " ", entry.casefold()).strip()
        for entry in re.split(r"[,;]", history)
    ]
    for entry in entries:
        if NON_PERSONAL_HISTORY.search(entry):
            continue
        for match in pattern.finditer(entry):
            if not NEGATED_MENTION.search(entry[:match.start()]):
                return 1

    if not any(entries) or any(entry and entry in UNKNOWN_HISTORY for entry in entries):
        return None
    return 0


def preprocess_snoring(
    csv_path: str | Path = DEFAULT_FILE,
    *,
    source_column: str = "Sleep_Disorders",
    include_snorting: bool = True,
) -> pd.DataFrame:
    """Return participant metadata with a nullable integer snoring_history.

    1 indicates a documented mention, 0 indicates a recorded field without
    a qualifying mention, and NA indicates missing or unknown information.
    Use include_snorting=False to count only explicit snoring variants.
    """
    participants = preprocess_participant_info(csv_path)
    if source_column not in participants.columns:
        raise ValueError(f"Missing required column: {source_column}")

    pattern = SNORING_OR_SNORTING if include_snorting else SNORING
    participants["snoring_history"] = (
        participants[source_column]
        .map(lambda history: _snoring_history(history, pattern))
        .astype("Int8")
    )
    return participants
