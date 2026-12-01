"""Respiratory events and a 1-second time series of wristband + PSG signals.

Typical use::

    from dreamt.events import load_events, load_1hz, event_locked
    events = load_events()      # one row per scored respiratory event (cached)
    sec = load_1hz()            # one row per second of every 100 Hz recording, all participants (cached)

The 1-second series is built from the 100 Hz files only. They hold the E4 wristband signals aligned with the
PSG, whereas the wristband signals in the 64 Hz files drift by up to about a minute over the night (see
dreamt/sync.py). The 100 Hz files often start later than PSG scoring, so the series misses the first part of
some nights. Event times are the same in both folders (they come from the PSG).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import EVENT_COLS, SLEEP_STAGES, STAGES
from .data import cached_parquet, list_participants, load_epochs, load_signals
from .physio import ecg_heart_rate, ppg_heart_rate

EVENTS_VERSION = 1
SERIES_VERSION = 3  # v3: everything from the PSG-aligned 100 Hz files; PPG heart rate and breathing added

EVENT_LABELS = {
    "Obstructive_Apnea": "Obstructive apnea",
    "Central_Apnea": "Central apnea",
    "Hypopnea": "Hypopnea",
    "Multiple_Events": "Multiple events",
}


# --------------------------------------------------------------------------- events
def participant_events(sid: str, scoring_start_s: float) -> pd.DataFrame:
    """One row per event (a run of 1s in an event column of the 64 Hz file)."""
    sig = load_signals(sid, ["TIMESTAMP", "Sleep_Stage", *EVENT_COLS])
    t = sig["TIMESTAMP"].to_numpy()
    stage = sig["Sleep_Stage"].astype(str).to_numpy()
    rows = []
    for col in EVENT_COLS:
        x = sig[col].to_numpy()
        d = np.diff(np.r_[0, x, 0])
        start, end = np.flatnonzero(d == 1), np.flatnonzero(d == -1)  # end is exclusive
        if not len(start):
            continue
        rows.append(pd.DataFrame({
            "SID": sid, "type": col,
            "onset_s": t[start], "end_s": t[end - 1],
            "duration_s": (end - start) / 64,
            "stage": stage[start],
            "hours": (t[start] - scoring_start_s) / 3600,
        }))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def build_events() -> pd.DataFrame:
    epochs = load_epochs()
    first = epochs.groupby("SID")["t_start_s"].min()
    return pd.concat([participant_events(sid, first[sid]) for sid in first.index], ignore_index=True)


def load_events(rebuild: bool = False) -> pd.DataFrame:
    """All scored respiratory events: SID, type, onset_s, end_s, duration_s, stage at onset, hours into the night."""
    ev = cached_parquet(f"events_v{EVENTS_VERSION}", build_events, rebuild=rebuild)
    ev["stage"] = pd.Categorical(ev["stage"], categories=["P", *STAGES, "Missing"])
    ev["in_sleep"] = ev["stage"].isin(SLEEP_STAGES)
    return ev


# --------------------------------------------------------------------------- 1 Hz series
SERIES_COLUMNS = {
    # wristband (E4, as stored in the PSG-aligned 100 Hz files)
    "hr": "E4 heart rate (bpm, the E4's own smoothed estimate)",
    "hr_ppg": "Heart rate from wristband pulse peaks, beat by beat (bpm)",
    "bvp_std": "Pulse amplitude, SD of BVP within the second",
    "acc_std": "Movement, SD of acceleration magnitude within the second (g)",
    "eda": "Skin conductance (µS)",
    "temp": "Skin temperature (°C)",
    # PSG
    "hr_ecg": "Heart rate from ECG R-peaks (bpm)",
    "sao2": "Blood oxygen saturation (%), values outside 50-100 removed",
    "airflow": "Nasal airflow amplitude (PTAF, moving SD over 4 s)",
    "thorax": "Chest breathing-effort amplitude (moving SD over 4 s)",
    "abdomen": "Abdominal breathing-effort amplitude (moving SD over 4 s)",
}


def participant_1hz(sid: str) -> pd.DataFrame:
    """Per-second summary of one participant's 100 Hz recording."""
    fs = 100
    sig = load_signals(sid, ["TIMESTAMP", "Sleep_Stage", "HR", "EDA", "TEMP", "BVP", "ACC_X", "ACC_Y", "ACC_Z",
                             "SAO2", "ECG", "PTAF", "THORAX", "ABDOMEN", *EVENT_COLS], source="100Hz")
    t = sig["TIMESTAMP"].to_numpy()
    sec = np.floor(t).astype(np.int64)

    sao2 = sig["SAO2"].to_numpy(dtype=np.float64) * 100  # stored as a fraction
    sao2[(sao2 < 50) | (sao2 > 100)] = np.nan              # sensor dropouts (0) and invalid values (e.g. 1200)
    acc = np.sqrt(sig["ACC_X"].astype(np.float64) ** 2 + sig["ACC_Y"] ** 2 + sig["ACC_Z"] ** 2) / 64
    breath = {name: sig[col].astype(np.float64).rolling(4 * fs, center=True, min_periods=fs).std()
              for name, col in [("airflow", "PTAF"), ("thorax", "THORAX"), ("abdomen", "ABDOMEN")]}

    df = pd.DataFrame({
        "t": sec, "hr": sig["HR"].to_numpy(), "eda": sig["EDA"].to_numpy(), "temp": sig["TEMP"].to_numpy(),
        "bvp": sig["BVP"].to_numpy(), "acc": acc.to_numpy(), "sao2": sao2,
        **{k: v.to_numpy() for k, v in breath.items()},
        "event": sig[EVENT_COLS].to_numpy().max(axis=1),
    })
    g = df.groupby("t")
    out = pd.DataFrame({
        "hr": g["hr"].mean(), "eda": g["eda"].mean(), "temp": g["temp"].mean(),
        "bvp_std": g["bvp"].std(), "acc_std": g["acc"].std(), "sao2": g["sao2"].mean(),
        "airflow": g["airflow"].mean(), "thorax": g["thorax"].mean(), "abdomen": g["abdomen"].mean(),
        "event": g["event"].max().astype(bool),
    })
    out["stage"] = sig.groupby(sec)["Sleep_Stage"].first().astype(str).to_numpy()
    out["hr_ecg"] = ecg_heart_rate(t, sig["ECG"].to_numpy(dtype=np.float64), fs).reindex(out.index)
    out["hr_ppg"] = ppg_heart_rate(t, sig["BVP"].to_numpy(dtype=np.float64), fs).reindex(out.index)

    out = out.reindex(np.arange(out.index.min(), out.index.max() + 1))  # guarantee one row per second
    out = out.rename_axis("t").reset_index()
    out.insert(0, "SID", sid)
    for col in SERIES_COLUMNS:
        out[col] = out[col].astype(np.float32)
    return out


def build_1hz(verbose: bool = True) -> pd.DataFrame:
    sids = list_participants("100Hz")
    parts = []
    for i, sid in enumerate(sids, 1):
        parts.append(participant_1hz(sid))
        if verbose and (i % 10 == 0 or i == len(sids)):
            print(f"[1 Hz series] {i}/{len(sids)} participants")
    return pd.concat(parts, ignore_index=True)


def load_1hz(rebuild: bool = False) -> pd.DataFrame:
    """One row per second of every 100 Hz recording, all participants (columns: see SERIES_COLUMNS).

    Also: event (any respiratory event in that second) and stage. First run ~10 minutes (needs the 100 Hz
    Parquet copies, created automatically), then cached.
    """
    sec = cached_parquet(f"series_1hz_v{SERIES_VERSION}", build_1hz, rebuild=rebuild)
    sec["stage"] = pd.Categorical(sec["stage"], categories=[*STAGES, "Missing"])
    return sec


# --------------------------------------------------------------------------- event-locked windows
def event_locked(sec: pd.DataFrame, times: pd.DataFrame, column: str, before: int = 60,
                 after: int = 60) -> pd.DataFrame:
    """Values of ``column`` from ``before`` s before to ``after`` s after each reference time.

    ``times`` needs columns SID and t_ref (seconds, same axis as TIMESTAMP). Returns one row per reference
    time and one column per second offset (-before .. +after); NaN where the window leaves the recording.
    """
    offsets = np.arange(-before, after + 1)
    refs = dict(tuple(times.groupby("SID")))
    out = []
    for sid, s in sec[sec["SID"].isin(list(refs))].groupby("SID", observed=True):
        ref = refs[sid]
        t0 = int(s["t"].iloc[0])
        values = s[column].to_numpy(dtype=np.float64)
        idx = np.round(ref["t_ref"].to_numpy()).astype(np.int64)[:, None] - t0 + offsets
        ok = (idx >= 0) & (idx < len(values))
        win = np.where(ok, values[np.clip(idx, 0, len(values) - 1)], np.nan)
        out.append(pd.DataFrame(win, index=ref.index, columns=offsets))
    return pd.concat(out) if out else pd.DataFrame(columns=offsets)
