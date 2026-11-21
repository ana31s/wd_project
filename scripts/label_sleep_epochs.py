"""Label complete 30-second REM/NREM epochs in a preprocessed DREAMT CSV."""

from __future__ import annotations

import csv
import math
import os
from itertools import groupby
from pathlib import Path
from tempfile import NamedTemporaryFile

FS = 64
EPOCH_SECONDS = 30
EPOCH_SAMPLES = FS * EPOCH_SECONDS
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "data" / "data_64Hz_epochs"
EPOCH_COLUMNS = ("epoch_id", "epoch_start_s", "epoch_end_s")


def label_file_epochs(
    csv_path: str | Path,
    psg_epoch_origin_s: float,
    output_path: str | Path | None = None,
) -> dict:
    """Save complete single-class epochs and return the output path and counts.

    Epoch bounds are half-open: [epoch_start_s, epoch_end_s). Epoch IDs are
    local to this recording and may have gaps.
    """
    source = Path(csv_path)
    destination = Path(output_path) if output_path is not None else DEFAULT_OUTPUT / source.name
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Output already exists: {destination}")

    origin_s = float(psg_epoch_origin_s)
    if not math.isfinite(origin_s) or not 0 <= origin_s < EPOCH_SECONDS:
        raise ValueError("PSG epoch offset must be finite and in [0, 30) seconds")

    counts = {"kept_epochs": 0, "incomplete_epochs": 0, "mixed_stage_epochs": 0}
    temp_path = None
    try:
        with source.open(encoding="utf-8-sig", newline="") as input_file:
            reader = csv.reader(input_file, strict=True)
            columns = next(reader, [])
            if not {"TIMESTAMP", "Sleep_Stage_Grouped"}.issubset(columns):
                raise ValueError(f"{source}: TIMESTAMP and Sleep_Stage_Grouped are required")
            if len(set(columns)) != len(columns) or set(EPOCH_COLUMNS).intersection(columns):
                raise ValueError(f"{source}: duplicate columns or existing epoch labels")

            time_index = columns.index("TIMESTAMP")
            stage_index = columns.index("Sleep_Stage_Grouped")

            def epoch_rows():
                previous_sample = None
                for row in reader:
                    if len(row) != len(columns):
                        raise ValueError(f"{source}:{reader.line_num}: invalid row length")
                    try:
                        position = (float(row[time_index]) - origin_s) * FS
                        sample = round(position)
                    except (ValueError, OverflowError) as error:
                        raise ValueError(f"{source}:{reader.line_num}: invalid timestamp") from error
                    if abs(position - sample) > 1e-4:
                        raise ValueError(f"{source}:{reader.line_num}: timestamp off the 64 Hz grid")
                    if previous_sample is not None and sample <= previous_sample:
                        raise ValueError(f"{source}:{reader.line_num}: timestamps must increase")
                    if row[stage_index].strip() not in {"R", "NR"}:
                        raise ValueError(f"{source}:{reader.line_num}: expected stage R or NR")
                    previous_sample = sample
                    yield sample // EPOCH_SAMPLES, row

            destination.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(
                mode="w", encoding="utf-8", newline="", dir=destination.parent,
                prefix=".epochs-", suffix=".tmp", delete=False,
            ) as output_file:
                temp_path = Path(output_file.name)
                writer = csv.writer(output_file)
                writer.writerow(columns + list(EPOCH_COLUMNS))

                for epoch_id, group in groupby(epoch_rows(), key=lambda item: item[0]):
                    rows = [row for _, row in group]
                    if len(rows) != EPOCH_SAMPLES:
                        counts["incomplete_epochs"] += 1
                        continue
                    stages = {row[stage_index].strip() for row in rows}
                    if len(stages) != 1:
                        counts["mixed_stage_epochs"] += 1
                        continue
                    start = origin_s + epoch_id * EPOCH_SECONDS
                    labels = [epoch_id, start, start + EPOCH_SECONDS]
                    writer.writerows(row + labels for row in rows)
                    counts["kept_epochs"] += 1

        os.link(temp_path, destination)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)

    return {"output_path": destination, **counts}
