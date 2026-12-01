"""PSG-derived tables from the 100 Hz files (cached)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import STAGES
from .data import cached_parquet, load_epochs, load_signals
from .physio import epoch_band_power

EEG_VERSION = 1


def build_eeg_bandpower(channel: str = "C4-M1", verbose: bool = True) -> pd.DataFrame:
    epochs = load_epochs("100Hz")
    parts = []
    groups = list(epochs.groupby("SID"))
    for i, (sid, ep) in enumerate(groups, 1):
        sig = load_signals(sid, ["TIMESTAMP", channel], source="100Hz")
        starts = np.searchsorted(sig["TIMESTAMP"].to_numpy(), ep["t_start_s"].to_numpy() - 0.005)
        bp = epoch_band_power(sig[channel].to_numpy(dtype=np.float64), starts, fs=100)
        bp.insert(0, "SID", sid)
        bp.insert(1, "epoch", ep["epoch"].to_numpy())
        bp.insert(2, "stage", ep["stage"].astype(str).to_numpy())
        parts.append(bp)
        if verbose and (i % 10 == 0 or i == len(groups)):
            print(f"[EEG {channel}] {i}/{len(groups)} participants")
    return pd.concat(parts, ignore_index=True)


def load_eeg_bandpower(channel: str = "C4-M1", rebuild: bool = False) -> pd.DataFrame:
    """Relative EEG band power (% of 0.5-30 Hz) per 30 s epoch of the 100 Hz files. First run ~3 min."""
    name = f"eeg_bandpower_{channel.replace(' ', '')}_v{EEG_VERSION}"
    bp = cached_parquet(name, lambda: build_eeg_bandpower(channel), rebuild=rebuild)
    bp["stage"] = pd.Categorical(bp["stage"], categories=STAGES + ["Missing"])
    return bp
