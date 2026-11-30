"""Plot a short raw BVP interval alongside its amplitude diagnostics."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from src.prv.segments import BVPContinuousSegment
from src.models.signals import validate_interval


def plot_pwa_interval(
    segment: BVPContinuousSegment,
    beats: pd.DataFrame,
    events: pd.DataFrame,
    start: float,
    end: float,
) -> tuple[Figure, tuple[Axes, Axes]]:
    """Show raw samples, pulse landmarks, baseline, invalid beats and event spans."""
    validate_interval(start, end)
    if end <= start or start >= segment.end_s or end <= segment.start_s:
        raise ValueError("Choose a positive interval overlapping the segment")
    left, right = np.searchsorted(segment.timestamps, [start, end])
    visible = beats.loc[
        beats["segment_id"].eq(segment.segment_id)
        & beats["peak_timestamp"].ge(start) & beats["peak_timestamp"].lt(end)
    ]
    valid = visible.loc[visible["amplitude_valid"].astype(bool)]
    invalid = visible.loc[~visible["amplitude_valid"].astype(bool)]

    figure, (wave, amplitude) = plt.subplots(2, 1, sharex=True, figsize=(12, 5), layout="constrained")
    wave.plot(segment.timestamps[left:right], segment.values[left:right], color="0.35", label="Raw BVP")
    wave.scatter(valid["peak_timestamp"], valid["peak_value"], s=13, label="Peaks")
    wave.scatter(valid["trough_timestamp"], valid["trough_value"], marker="v", s=15, label="Troughs")
    wave.scatter(invalid["peak_timestamp"], invalid["peak_value"], marker="x", color="tab:red",
                 label="Invalid pulse peaks")
    wave.scatter(invalid["trough_timestamp"], invalid["trough_value"], marker="v", s=15,
                 color="tab:red", label="Invalid pairing troughs")
    amplitude.plot(visible["peak_timestamp"], visible["pulse_amplitude"].where(
        visible["amplitude_valid"].astype(bool)
    ), ".", color="tab:blue", label="Valid amplitudes")
    amplitude.plot(visible["peak_timestamp"], visible["baseline_amplitude"], color="tab:green",
                   label="Local baseline")
    finite_invalid = np.isfinite(invalid["pulse_amplitude"].to_numpy(dtype=float))
    amplitude.scatter(invalid["peak_timestamp"], invalid["pulse_amplitude"].where(finite_invalid, 0),
                      marker="x", color="tab:red", label="Invalid amplitudes (unmeasured at zero)")

    spans = events.loc[
        events["segment_id"].eq(segment.segment_id)
        & events["end_timestamp"].gt(start) & events["start_timestamp"].lt(end)
    ]
    for index, event in enumerate(spans.itertuples(index=False)):
        for axis in (wave, amplitude):
            axis.axvspan(event.start_timestamp, event.end_timestamp, color="tab:orange", alpha=0.2,
                         label="Detected drop" if index == 0 else None)
    wave.set(title=f"{segment.participant_id} · {segment.segment_id}", ylabel="Raw BVP (a.u.)")
    amplitude.set(xlabel="Recording timestamp (s)", ylabel="Pulse amplitude (a.u.)", xlim=(start, end))
    for axis in (wave, amplitude):
        axis.legend(loc="upper right", fontsize="small")
    return figure, (wave, amplitude)
