import argparse
import csv
import sys
from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import Dict


# Allow this script to be run directly from the scripts directory.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
	sys.path.insert(0, str(PROJECT_ROOT))

from classes.point import Point
from classes.signals import Signals


def _convert_value(value: str):
	value = value.strip()
	try:
		number = float(value)
	except ValueError:
		return value
	return int(number) if number.is_integer() else number


def read_signals(csv_path: Path) -> Signals:
	"""Read one CSV file, using each data row to create a Point."""
	point_fields = [field.name for field in fields(Point)] if is_dataclass(Point) else []
	points = []

	with csv_path.open("r", newline="", encoding="utf-8-sig") as csv_file:
		reader = csv.DictReader(csv_file)
		if not reader.fieldnames:
			return Signals()

		for row in reader:
			values = {key: _convert_value(value) for key, value in row.items() if key and value is not None}
			if point_fields and all(name in values for name in point_fields):
				point = Point(**{name: values[name] for name in point_fields})
			else:
				# Preserve CSV column order when its headers differ from Point's field names.
				ordered_values = [_convert_value(value) for value in row.values() if value is not None]
				point = Point(*ordered_values[:len(point_fields)]) if point_fields else Point(**values)
			points.append(point)

	return Signals(points=points)


def read_all(directory: Path, pattern: str = "*_whole_df.csv") -> Dict[str, Signals]:
	"""Return a Signals object for each CSV matching the filename pattern."""
	return {path.stem: read_signals(path) for path in sorted(directory.glob(pattern))}


if __name__ == "__main__":
	parser = argparse.ArgumentParser(description="Load CSV files as Signals objects.")
	parser.add_argument("path", nargs="?", type=Path, default=PROJECT_ROOT)
	parser.add_argument("--pattern", default="*_whole_df.csv")
	args = parser.parse_args()

	if args.path.is_file():
		signals_by_file = {args.path.stem: read_signals(args.path)}
	else:
		signals_by_file = read_all(args.path, args.pattern)

	# Keep the loaded objects available to importers and provide a concise CLI summary.
	for filename, signals in signals_by_file.items():
		print(f"{filename}: {len(signals.points)} points")
