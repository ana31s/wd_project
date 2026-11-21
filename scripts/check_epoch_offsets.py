"""Check 30-second PSG epoch alignment in the original DREAMT 64 Hz CSVs."""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

DEFAULT_FOLDER = Path(__file__).resolve().parents[1] / "data" / "data_64Hz"
FS = 64
EPOCH_SAMPLES = 30 * FS
LABELED_STAGES = {"W", "R", "N1", "N2", "N3"}


def check_file(csv_path: str | Path) -> dict:
    """Summarize offsets of adjacent labeled sleep-stage transitions."""
    path = Path(csv_path)
    offset_counts = Counter()
    previous_sample = None
    previous_stage = None

    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        columns = next(reader, [])
        if not {"TIMESTAMP", "Sleep_Stage"}.issubset(columns):
            raise ValueError(f"{path}: TIMESTAMP and Sleep_Stage are required")

        time_index = columns.index("TIMESTAMP")
        stage_index = columns.index("Sleep_Stage")
        for row in reader:
            try:
                sample = round(float(row[time_index]) * FS)
                stage = row[stage_index].strip()
            except (IndexError, ValueError, OverflowError) as error:
                raise ValueError(f"{path}:{reader.line_num}: invalid timestamp or row") from error

            if (
                previous_sample == sample - 1
                and stage != previous_stage
                and stage in LABELED_STAGES
                and previous_stage in LABELED_STAGES
            ):
                offset_counts[sample % EPOCH_SAMPLES] += 1

            previous_sample = sample
            previous_stage = stage

    offsets = {sample / FS: count for sample, count in sorted(offset_counts.items())}
    if len(offsets) == 1:
        status = "consistent"
        origin = next(iter(offsets))
    else:
        status = "multiple_offsets" if offsets else "no_transitions"
        origin = None

    return {
        "patient_id": path.stem.removesuffix("_whole_df"),
        "status": status,
        "psg_epoch_origin_s": origin,
        "n_transitions": sum(offsets.values()),
        "offset_counts": offsets,
    }


def check_folder(data_folder: str | Path = DEFAULT_FOLDER) -> list[dict]:
    """Check all original participant files, one file at a time."""
    folder = Path(data_folder)
    files = sorted(path for path in folder.glob("*_whole_df.csv") if path.is_file())
    if not files:
        raise FileNotFoundError(f"No *_whole_df.csv files found in {folder}")
    return [check_file(path) for path in files]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_folder", nargs="?", type=Path, default=DEFAULT_FOLDER)
    args = parser.parse_args()
    try:
        results = check_folder(args.data_folder)
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(1, f"Error: {error}\n")

    writer = csv.DictWriter(sys.stdout, fieldnames=list(results[0]))
    writer.writeheader()
    writer.writerows(results)


if __name__ == "__main__":
    main()
