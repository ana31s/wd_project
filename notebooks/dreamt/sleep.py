"""Sleep summary measures computed from the 30 s epoch table."""
import numpy as np
import pandas as pd

from .config import EPOCH_S, SLEEP_STAGES, STAGES

METRIC_LABELS = {
    "TIB_h": "Time in bed (h)", "TST_h": "Total sleep time (h)", "SE_%": "Sleep efficiency (%)",
    "SOL_min": "Sleep onset latency (min)", "REM_latency_min": "REM latency (min)", "WASO_min": "WASO (min)",
    "awakenings": "Awakenings (n)", "shifts_per_h": "Stage shifts per hour",
    "N1_%": "N1 (% of TST)", "N2_%": "N2 (% of TST)", "N3_%": "N3 (% of TST)", "R_%": "REM (% of TST)",
}

# Approximate typical ranges for healthy adults (they shift with age)
REFERENCE = {"SE_%": (85, 100), "SOL_min": (0, 30), "REM_latency_min": (70, 120), "WASO_min": (0, 30),
             "N1_%": (2, 5), "N2_%": (45, 55), "N3_%": (13, 23), "R_%": (20, 25)}


def sleep_metrics(stage) -> pd.Series:
    """Sleep summary measures for one night, given its sequence of epoch labels (see notebook section 2)."""
    s = np.asarray(stage, dtype=str)
    epoch_min = EPOCH_S / 60
    is_scored, is_sleep = np.isin(s, STAGES), np.isin(s, SLEEP_STAGES)
    m = {"TIB_h": is_scored.sum() * epoch_min / 60, "TST_h": is_sleep.sum() * epoch_min / 60}
    m["SE_%"] = 100 * m["TST_h"] / m["TIB_h"] if m["TIB_h"] else np.nan
    if is_sleep.any():
        onset = int(np.argmax(is_sleep))
        last = len(s) - 1 - int(np.argmax(is_sleep[::-1]))
        wake = (s[onset:last + 1] == "W").astype(int)
        rem = np.flatnonzero(s == "R")
        m["SOL_min"] = onset * epoch_min
        m["REM_latency_min"] = (rem[0] - onset) * epoch_min if len(rem) else np.nan
        m["WASO_min"] = wake.sum() * epoch_min
        m["awakenings"] = int(((wake[1:] == 1) & (wake[:-1] == 0)).sum())
    sc = s[is_scored]
    m["shifts_per_h"] = (sc[1:] != sc[:-1]).sum() / m["TIB_h"] if m["TIB_h"] else np.nan
    for st in SLEEP_STAGES:
        m[f"{st}_%"] = 100 * (s == st).sum() / is_sleep.sum() if is_sleep.any() else np.nan
    return pd.Series(m)


def sleep_metrics_table(epochs: pd.DataFrame) -> pd.DataFrame:
    """One row of sleep measures per participant (index = SID). Takes about a second, so it is not cached."""
    return epochs.groupby("SID")["stage"].apply(sleep_metrics).unstack()


def transition_counts(epochs: pd.DataFrame) -> pd.DataFrame:
    """Counts of stage -> next-stage transitions pooled over participants ('Missing' epochs skipped)."""
    idx = {s: i for i, s in enumerate(STAGES)}
    trans = np.zeros((len(STAGES), len(STAGES)))
    for _, ep in epochs.groupby("SID"):
        codes = ep["stage"].astype(str).map(idx).to_numpy(dtype=float)  # 'Missing' -> NaN
        a, b = codes[:-1], codes[1:]
        ok = ~np.isnan(a) & ~np.isnan(b)
        np.add.at(trans, (a[ok].astype(int), b[ok].astype(int)), 1)
    return pd.DataFrame(trans, index=STAGES, columns=STAGES)
