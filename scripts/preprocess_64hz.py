"""Stream DREAMT wearable CSVs into separate REM/NREM analysis copies.

Uses only the standard library. TIMESTAMP retains its original values and
gaps. Sleep_Stage retains the original PSG label for each kept row.
"""

from __future__ import annotations

import argparse
import csv
import os
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DEFAULT_INPUT = DATA_DIR / "data_64Hz"
DEFAULT_OUTPUT = DATA_DIR / "data_64Hz_preprocessed"

GROUPED_STAGE = "Sleep_Stage_Grouped"
STAGE_GROUPS = {"N1": "NR", "N2": "NR", "N3": "NR", "R": "R"}
MISSING = frozenset(("", "nan", "na", "n/a", "null", "none", "missing", "<na>"))
APNEA_COLUMNS = ("Obstructive_Apnea", "Central_Apnea", "Hypopnea", "Mixed_Apnea", "Multiple_Events")


def preprocess_file(source: str | Path, destination: str | Path) -> dict[str, int]:
    """Write one new CSV and return input, kept, and excluded row counts."""
    source = Path(source)
    destination = Path(destination)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Output already exists: {destination}")

    counts = Counter(input_rows=0, kept_rows=0, excluded_rows=0)
    temporary_path = None
    try:
        with source.open(encoding="utf-8-sig", newline="") as input_file:
            reader = csv.reader(input_file, strict=True)
            columns = next(reader, [])
            required = {"TIMESTAMP", "Sleep_Stage"}
            if not required.issubset(columns):
                raise ValueError(f"{source}: missing columns {sorted(required - set(columns))}")
            if len(set(columns)) != len(columns) or GROUPED_STAGE in columns:
                raise ValueError(f"{source}: duplicate columns or existing {GROUPED_STAGE}")

            stage_index = columns.index("Sleep_Stage")
            apnea_indices = [columns.index(name) for name in APNEA_COLUMNS if name in columns]
            absent_apnea = [name for name in APNEA_COLUMNS if name not in columns]
            added_apnea_values = ["0"] * len(absent_apnea)

            destination.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(
                mode="w", encoding="utf-8", newline="", dir=destination.parent,
                prefix=".preprocess-", suffix=".tmp", delete=False,
            ) as output_file:
                temporary_path = Path(output_file.name)
                writer = csv.writer(output_file)
                writer.writerow(columns + absent_apnea + [GROUPED_STAGE])
                for row in reader:
                    if len(row) != len(columns):
                        raise ValueError(f"{source}:{reader.line_num}: unexpected number of fields")

                    counts["input_rows"] += 1
                    stage = row[stage_index].strip()
                    grouped_stage = STAGE_GROUPS.get(stage)
                    if grouped_stage is None:
                        if stage not in {"P", "W"} and stage.lower() not in MISSING:
                            raise ValueError(f"{source}:{reader.line_num}: unknown stage {stage!r}")
                        counts["excluded_rows"] += 1
                        continue

                    for index in apnea_indices:
                        if row[index].strip().lower() in MISSING:
                            row[index] = "0"

                    writer.writerow(row + added_apnea_values + [grouped_stage])
                    counts["kept_rows"] += 1

        # Publish a complete output without overwriting any existing file.
        os.link(temporary_path, destination)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

    return dict(counts)


def preprocess_folder(
    source_folder: str | Path = DEFAULT_INPUT,
    output_folder: str | Path = DEFAULT_OUTPUT,
) -> dict[str, dict[str, int]]:
    """Process participant files sequentially and return counts by filename."""
    source_folder = Path(source_folder)
    output_folder = Path(output_folder)
    sources = sorted(path for path in source_folder.glob("*_whole_df.csv") if path.is_file())
    if not sources:
        raise FileNotFoundError(f"No *_whole_df.csv files found in {source_folder}")

    # Check every destination before starting a potentially long batch.
    for source in sources:
        destination = output_folder / source.name
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(f"Output already exists: {destination}")

    return {
        source.name: preprocess_file(source, output_folder / source.name)
        for source in sources
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    try:
        if args.source.is_file():
            results = {
                args.source.name: preprocess_file(args.source, args.output_dir / args.source.name)
            }
        else:
            results = preprocess_folder(args.source, args.output_dir)
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(1, f"Error: {error}\n")

    for filename, counts in results.items():
        print(
            f"{filename}: {counts['kept_rows']:,}/{counts['input_rows']:,} rows kept "
            f"({counts['excluded_rows']:,} excluded)"
        )


if __name__ == "__main__":
    main()
