"""Participant metadata and configurable AHI categories."""

from dataclasses import dataclass, field
from math import isfinite
from numbers import Real
import re
from typing import Callable, Mapping

from src.config import AHIClassificationConfig

_HYPERTENSION = re.compile(
    r"\b(?:hypertension|hypertention|hyper\s+tension|hypertensive|htn|"
    r"high\s+(?:blood\s+pressure|bp))\b"
)
_NEGATION = re.compile(
    r"\b(?:no|not|denies|without|negative\s+for|never\s+had|free\s+of)\b"
)
_UNCERTAIN = re.compile(
    r"(?:\?|(?:\b(?:possible|possibly|suspected|questionable|uncertain|unclear|"
    r"unsure|unknown|rule\s+out|r/?o)\b))"
)
_FAMILY_HISTORY = re.compile(
    r"\b(?:family\s+(?:history|hx)(?:\s+of)?|fhx(?:\s+of)?)$"
)
_UNKNOWN_HISTORY = {
    "", "na", "n a", "n/a", "nan", "unknown", "missing", "not available",
    "not recorded", "not documented",
}


def extract_hypertension_status(history: str | None) -> str:
    """Classify medical-history text without treating absent text as a negative.

    The returned values are ``reported``, ``not_reported``, or ``unknown``.
    Family-history-only and ambiguous mentions are unknown.
    """
    if history is None or not isinstance(history, str):
        return "unknown"
    entries = [
        re.sub(r"[^\w/?]+", " ", entry).strip()
        for entry in re.split(r"[,;.!]", history.casefold())
    ]
    normalized = " ".join(entries).strip()
    if normalized in _UNKNOWN_HISTORY:
        return "unknown"
    if normalized in {"none", "nil", "no past medical history", "no medical history"}:
        return "not_reported"

    positive = False
    negative = False
    uncertain = False
    for entry in entries:
        for match in _HYPERTENSION.finditer(entry):
            prefix = entry[:match.start()].split()[-6:]
            prefix_text = " ".join(prefix)
            suffix_text = entry[match.end():].strip()
            if _FAMILY_HISTORY.search(prefix_text):
                uncertain = True
            elif _UNCERTAIN.search(entry):
                uncertain = True
            elif _NEGATION.search(prefix_text) or re.match(
                r"^(?:(?:is|was)\s+)?(?:no|absent|negative|denied|not\s+present|not\s+reported)\b",
                suffix_text,
            ):
                negative = True
            else:
                positive = True

    if positive and negative:
        return "unknown"
    if positive:
        return "reported"
    if negative:
        return "not_reported"
    if uncertain:
        return "unknown"
    return "not_reported"


@dataclass(frozen=True)
class PatientInfo:
    patient_id: str
    age: float | None = None
    sex: str | None = None
    bmi: float | None = None
    ahi: float | None = None
    oahi: float | None = None
    medical_history: str | None = None
    sleep_disorders: str | None = None
    additional_metadata: Mapping[str, str | None] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        if self.ahi is None:
            return
        if isinstance(self.ahi, bool) or not isinstance(self.ahi, Real) or not isfinite(self.ahi):
            raise ValueError("AHI must be a finite nonnegative number or None")
        if self.ahi < 0:
            raise ValueError("AHI must be nonnegative")

    def classify_ahi(self, config: AHIClassificationConfig = AHIClassificationConfig()) -> str | None:
        if self.ahi is None:
            return None
        if self.ahi < config.moderate_threshold:
            return "low"
        if self.ahi < config.high_threshold:
            return "moderate"
        return "high"

    def history_indicator(self, rule: Callable[[str], bool | None]) -> bool | None:
        """Apply a caller-supplied interpretation to available history text."""
        return None if self.medical_history is None else rule(self.medical_history)
