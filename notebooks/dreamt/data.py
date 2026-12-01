"""Loading DREAMT data with on-disk caching.

Typical use in a notebook::

    from dreamt.data import load_participants, load_epochs, load_signals
    info = load_participants()             # participant_info.csv, cleaned (instant)
    epochs = load_epochs()                 # one row per 30 s epoch, all participants (cached)
    sig = load_signals("S002", ["HR", "EDA", "Sleep_Stage"])   # raw 64 Hz signals of one participant (cached)
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

from .config import CACHE_DIR, DATA_DIR, EPOCH_S, EVENT_COLS, SEVERITY_CUTS, SEVERITY_ORDER, SOURCES, STAGES

# Bump a version when the code that produces that cache changes; the old file is then ignored and rebuilt.
EPOCHS_VERSION = 1
SIGNALS_VERSION = 1


# --------------------------------------------------------------------------- generic cache
def cached_parquet(name: str, build: Callable[[], pd.DataFrame], rebuild: bool = False) -> pd.DataFrame:
    """Return ``cache/<name>.parquet`` if it exists, otherwise run ``build()``, save the result and return it.

    Use this to pass results from one notebook to the next: the notebook that computes a table and the
    notebooks that use it can all call ``cached_parquet`` with the same name and builder, and only the
    first call pays the computation cost. Include a version in ``name`` (e.g. ``"features_v1"``).
    """
    path = CACHE_DIR / f"{name}.parquet"
    if path.exists() and not rebuild:
        return pd.read_parquet(path)
    df = build()
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path)
    return df


# --------------------------------------------------------------------------- raw files
def raw_path(sid: str, source: str = "64Hz") -> Path:
    src = SOURCES[source]
    return DATA_DIR / src["folder"] / f"{sid}{src['suffix']}"


def list_participants(source: str = "64Hz") -> list[str]:
    """IDs of all participants with a raw file in ``source`` ('64Hz' or '100Hz')."""
    src = SOURCES[source]
    return sorted(p.name[:4] for p in (DATA_DIR / src["folder"]).glob(f"S*{src['suffix']}"))


# --------------------------------------------------------------------------- participant info
COMPLAINT_MAP = {
    "osa": "OSA / sleep apnea", "sleep apnea": "OSA / sleep apnea", "h/o osa": "History of OSA",
    "snoring": "Snoring", "snore": "Snoring", "snort": "Snorting", "snorts": "Snorting",
    "difficulty breathing": "Difficulty breathing", "diffifulty breathing": "Difficulty breathing",
    "eds": "Excessive daytime sleepiness", "fatigue": "Fatigue", "chronic fatigue": "Fatigue",
    "hypersomnia": "Hypersomnia", "rls": "Restless legs (RLS)", "rbd": "REM behaviour disorder",
    "grind teeth": "Bruxism", "grinds teeth": "Bruxism", "bruxism": "Bruxism",
    "morning headaches": "Morning headaches", "headache": "Morning headaches",
    "insomnia": "Insomnia / staying asleep", "difficulty staying asleep": "Insomnia / staying asleep",
    "mci": "Mild cognitive impairment",
}


def _split_terms(text) -> set[str]:
    if pd.isna(text):
        return set()
    return {t.strip() for t in str(text).split(",")} - {"", "None", "none"}


def parse_comorbidities(info: pd.DataFrame) -> pd.Series:
    """Set of comorbidities per participant, from the comma-separated MEDICAL_HISTORY column."""
    return info["MEDICAL_HISTORY"].apply(_split_terms)


def parse_complaints(info: pd.DataFrame) -> pd.Series:
    """Set of standardised sleep complaints per participant (spelling variants merged via COMPLAINT_MAP)."""
    def parse(text):
        if pd.isna(text):
            return set()
        text = str(text).lower().replace(" and ", ", ").replace("osa snoring", "osa, snoring")  # malformed entries
        return {COMPLAINT_MAP.get(t, t) for t in _split_terms(text)}
    return info["Sleep_Disorders"].apply(parse)


def load_participants() -> pd.DataFrame:
    """participant_info.csv, cleaned and indexed by SID.

    Adds: MEAN_SAO2 as a number, AHI_SEVERITY (ordered category), MALE (0/1) and REPORTED_OSA (bool, OSA or
    sleep apnea mentioned in the medical history or sleep complaints).
    """
    info = pd.read_csv(DATA_DIR / "participant_info.csv")
    info = info.rename(columns={"Mean_SaO2": "MEAN_SAO2", "Arousal Index": "AROUSAL_INDEX"})
    info["MEAN_SAO2"] = info["MEAN_SAO2"].astype(str).str.rstrip("%").astype(float)  # "95%" -> 95.0
    info["AHI_SEVERITY"] = pd.cut(info["AHI"], bins=[-np.inf, *SEVERITY_CUTS, np.inf], right=False,
                                  labels=SEVERITY_ORDER)
    info["MALE"] = (info["GENDER"] == "M").astype(int)
    info = info.set_index("SID")
    info["REPORTED_OSA"] = (
        parse_complaints(info).apply(lambda s: bool(s & {"OSA / sleep apnea", "History of OSA"}))
        | parse_comorbidities(info).apply(lambda s: "sleep apnea" in {t.lower() for t in s})
    )
    return info


# --------------------------------------------------------------------------- 30 s epochs
def file_to_epochs(path: Path, fs: int) -> tuple[pd.DataFrame, dict]:
    """Epoch table of a raw CSV file (see signals_to_epochs)."""
    table = pacsv.read_csv(path, convert_options=pacsv.ConvertOptions(
        include_columns=["TIMESTAMP", "Sleep_Stage", *EVENT_COLS]))
    return signals_to_epochs(path.name[:4], table.to_pandas(), fs)


def signals_to_epochs(sid: str, df: pd.DataFrame, fs: int) -> tuple[pd.DataFrame, dict]:
    """One row per 30 s epoch, skipping the 'P' (preparation) phase.

    ``df`` needs TIMESTAMP, Sleep_Stage and the event columns (raw CSV: NaN/1, Parquet copy: 0/1).
    Epochs are rebuilt run by run (a run = consecutive samples with the same label) instead of on one fixed
    30 s grid, because in a few recordings the grid shifts part-way through the night (e.g. after a 'Missing'
    gap). Event columns are True if the event is present at any time within the epoch.
    """
    spe = fs * EPOCH_S  # samples per epoch
    stage = df["Sleep_Stage"].astype(str).to_numpy()
    timestamp = df["TIMESTAMP"].to_numpy()
    change = np.flatnonzero(stage[1:] != stage[:-1]) + 1
    run_starts, run_ends = np.r_[0, change], np.r_[change, len(stage)]

    starts, labels, off_grid = [], [], 0
    for a, b in zip(run_starts, run_ends):
        if stage[a] == "P":
            continue
        n_ep = int(round((b - a) / spe))
        off_grid += int((b - a) % spe != 0 and b != len(stage))  # last run may be cut short
        starts.extend(a + np.arange(n_ep) * spe)
        labels.extend([stage[a]] * n_ep)
    starts = np.asarray(starts, dtype=int)
    ends = np.minimum(starts + spe, len(stage))

    out = pd.DataFrame({"SID": sid, "epoch": np.arange(len(starts)), "t_start_s": timestamp[starts],
                        "stage": labels})
    for col in EVENT_COLS:
        present = df[col].fillna(0).to_numpy() > 0
        csum = np.r_[0, np.cumsum(present)]
        out[col] = (csum[ends] - csum[starts]) > 0
    first_scored = starts[0] if len(starts) else len(stage)
    rec = {"SID": sid, "recording_h": len(stage) / fs / 3600, "prep_min": first_scored / fs / 60,
           "n_epochs": len(starts), "off_grid_runs": off_grid}
    return out, rec


def _epoch_cache_paths(source: str) -> tuple[Path, Path]:
    tag = f"{source}_v{EPOCHS_VERSION}"
    return CACHE_DIR / f"epochs_{tag}.parquet", CACHE_DIR / f"recordings_{tag}.parquet"


def _build_epoch_tables(source: str, verbose: bool = True) -> None:
    fs = SOURCES[source]["fs"]
    sids = list_participants(source)
    parts, recs = [], []
    for i, sid in enumerate(sids, 1):
        ep, rec = signals_to_epochs(sid, load_signals(sid, ["TIMESTAMP", "Sleep_Stage", *EVENT_COLS], source), fs)
        parts.append(ep)
        recs.append(rec)
        if verbose and (i % 10 == 0 or i == len(sids)):
            print(f"[epochs {source}] {i}/{len(sids)} files processed")
    epochs_path, rec_path = _epoch_cache_paths(source)
    epochs_path.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(parts, ignore_index=True).to_parquet(epochs_path)
    pd.DataFrame(recs).set_index("SID").to_parquet(rec_path)


def load_epochs(source: str = "64Hz", rebuild: bool = False) -> pd.DataFrame:
    """All participants' 30 s epochs: SID, epoch, t_start_s, stage (category incl. 'Missing') and event flags.

    The first call reads only the label columns of every raw file (~1 min for 64 Hz) and caches the result.
    """
    epochs_path, _ = _epoch_cache_paths(source)
    if rebuild or not epochs_path.exists():
        _build_epoch_tables(source)
    epochs = pd.read_parquet(epochs_path)
    epochs["stage"] = pd.Categorical(epochs["stage"], categories=STAGES + ["Missing"])
    return epochs


def load_recordings(source: str = "64Hz", rebuild: bool = False) -> pd.DataFrame:
    """Per-participant recording summary (length, preparation phase, number of epochs, grid shifts)."""
    _, rec_path = _epoch_cache_paths(source)
    if rebuild or not rec_path.exists():
        _build_epoch_tables(source)
    return pd.read_parquet(rec_path)


# --------------------------------------------------------------------------- raw signals
def _signals_cache_path(sid: str, source: str) -> Path:
    return CACHE_DIR / f"signals_{source}_v{SIGNALS_VERSION}" / f"{sid}.parquet"


def convert_to_parquet(sid: str, source: str = "64Hz") -> Path:
    """Convert one raw CSV to a compressed Parquet copy in the cache and return its path.

    Changes from the CSV: signal columns are stored as float32 (halves the size; plenty of precision for
    these sensors), event columns become 0/1 integers, and Sleep_Stage is stored as a category.
    Column names are kept exactly as in the CSV.
    """
    out = _signals_cache_path(sid, source)
    table = pacsv.read_csv(raw_path(sid, source))
    columns = []
    for name in table.column_names:
        col = table[name]
        if name in EVENT_COLS:
            col = pc.is_valid(col).cast(pa.int8())
        elif name == "Sleep_Stage":
            col = col.dictionary_encode()
        elif name != "TIMESTAMP" and pa.types.is_floating(col.type):
            col = col.cast(pa.float32())
        columns.append(col)
    out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(columns, names=table.column_names), out, compression="zstd")
    return out


def convert_all_to_parquet(source: str = "64Hz", verbose: bool = True) -> None:
    """Convert every participant's raw CSV to Parquet, skipping those already converted.

    Optional: load_signals() converts on demand anyway. Running this once up front (64 Hz: ~4 min, ~1 GB;
    100 Hz: ~10 min, ~7-8 GB) makes later notebooks that loop over all participants fast from the start.
    """
    sids = list_participants(source)
    for i, sid in enumerate(sids, 1):
        if not _signals_cache_path(sid, source).exists():
            convert_to_parquet(sid, source)
        if verbose and (i % 10 == 0 or i == len(sids)):
            print(f"[signals {source}] {i}/{len(sids)} participants converted")


def load_signals(sid: str, columns: list[str] | None = None, source: str = "64Hz",
                 rebuild: bool = False) -> pd.DataFrame:
    """Raw signals of one participant (all columns, or only ``columns``).

    The first call converts the CSV to Parquet (a few seconds for 64 Hz, roughly 0.5-1 min for 100 Hz);
    later calls read only the requested columns from the Parquet copy, which is typically 10-100x faster.
    """
    path = _signals_cache_path(sid, source)
    if rebuild or not path.exists():
        convert_to_parquet(sid, source)
    return pd.read_parquet(path, columns=columns)
