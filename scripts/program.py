"""Main entry point for processing patient signal data."""

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
	sys.path.insert(0, str(PROJECT_ROOT))

from read_csv import read_signals


def main() -> None:
	parser = argparse.ArgumentParser(description="Load signal data for a patient.")
	parser.add_argument(
		"csv_path",
		nargs="?",
		type=Path,
		default=PROJECT_ROOT / "S002_whole_df.csv",
		help="CSV file containing the patient's signal data (default: S002_whole_df.csv)",
	)
	args = parser.parse_args()

	signals = read_signals(args.csv_path)
	
	print(f"S002: {len(signals.points)} points loaded from {args.csv_path}")
	return signals


if __name__ == "__main__":
	main()
