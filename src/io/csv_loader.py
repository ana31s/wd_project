"""Read projected DREAMT CSV columns in bounded chunks."""

import csv
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd

from src.models.signals import validate_interval, validate_timestamps

TIMESTAMP = "TIMESTAMP"


class CSVRecordingLoader:
    def __init__(self, path: Path, chunk_size: int) -> None:
        self.path = path
        self.chunk_size = chunk_size
        with path.open(encoding="utf-8-sig", newline="") as stream:
            self.columns = tuple(next(csv.reader(stream, strict=True), ()))
        if TIMESTAMP not in self.columns or len(set(self.columns)) != len(self.columns):
            raise ValueError(f"{path}: expected a unique header containing {TIMESTAMP}")

    def read_columns(
        self,
        columns: Iterable[str],
        interval: tuple[float, float] | None = None,
        *,
        text_columns: Iterable[str] = (),
    ) -> pd.DataFrame:
        """Read timestamp plus requested columns, retaining only matching rows."""
        selected = tuple(dict.fromkeys((TIMESTAMP, *columns)))
        missing = set(selected).difference(self.columns)
        if missing:
            raise ValueError(f"{self.path}: missing CSV columns {sorted(missing)}")
        if interval is not None:
            validate_interval(*interval)
        dtypes = dict.fromkeys(selected, np.float64)
        dtypes.update(dict.fromkeys(text_columns, str))
        parts = []
        previous = None
        try:
            with pd.read_csv(
                self.path, usecols=list(selected), dtype=dtypes, chunksize=self.chunk_size,
                encoding="utf-8-sig", keep_default_na=False,
                na_values={name: ["", "NaN", "nan", "NA"] for name in selected if dtypes[name] != str},
            ) as chunks:
                for chunk in chunks:
                    timestamps = chunk[TIMESTAMP].to_numpy()
                    validate_timestamps(timestamps)
                    if not len(timestamps):
                        continue
                    if previous is not None and timestamps[0] <= previous:
                        raise ValueError("Timestamps must increase across chunk boundaries")
                    previous = timestamps[-1]
                    if interval is None:
                        parts.append(chunk)
                    else:
                        left, right = np.searchsorted(timestamps, interval)
                        if left != right:
                            parts.append(chunk.iloc[left:right].copy())
        except ValueError as exc:
            raise ValueError(f"{self.path}: {exc}") from exc
        if not parts:
            return pd.DataFrame({name: pd.Series(dtype=dtypes[name]) for name in selected})
        return pd.concat(parts, ignore_index=True)[list(selected)]
