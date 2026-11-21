"""Simple pandas summaries of participant_info.csv, usable from a notebook."""

from pathlib import Path

import pandas as pd


DEFAULT_FILE = Path(__file__).resolve().parents[1] / "data" / "participant_info.csv"


def check_participant_info(csv_path=DEFAULT_FILE):
    """Return a dictionary of DataFrames; does not modify the source CSV.

    Mean_SaO2 values such as '91%' become numeric percentages (91, not 0.91).
    Literal 'None' is retained as a category, e.g. in MEDICAL_HISTORY.
    Unique categorical values exclude missing entries and preserve file order.
    Comma-separated medical histories/disorders are treated as complete strings,
    not split into individual diagnoses. SID is included as a categorical column.
    """
    df = pd.read_csv(
        csv_path,
        keep_default_na=False,
        na_values=["", "NA", "N/A", "NaN", "nan"],
    )
    # Treat whitespace-only entries as missing, retaining literal 'None'.
    df = df.replace(r"^\s*$", pd.NA, regex=True)
    if "Mean_SaO2" in df.columns:
        df["Mean_SaO2"] = pd.to_numeric(
            df["Mean_SaO2"].astype("string").str.strip().str.rstrip("%"),
            errors="raise",
        )

    numeric = df.select_dtypes(include="number")
    categorical = df.select_dtypes(exclude="number")

    return {
        "numeric_statistics": numeric.describe() if not numeric.empty else pd.DataFrame(),
        "categorical_statistics": categorical.describe() if not categorical.empty else pd.DataFrame(),
        "missing_values": pd.DataFrame({
            "missing_count": df.isna().sum(),
            "missing_pct": df.isna().mean() * 100,
        }),
        "categorical_unique_values": pd.DataFrame([
            {
                "column": column,
                "n_unique": categorical[column].nunique(dropna=True),
                "unique_values": categorical[column].dropna().unique().tolist(),
            }
            for column in categorical.columns
        ], columns=["column", "n_unique", "unique_values"]).set_index("column"),
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", nargs="?", default=DEFAULT_FILE)
    args = parser.parse_args()
    for name, table in check_participant_info(args.csv_path).items():
        print(f"\n{name}\n{table.to_string()}")
