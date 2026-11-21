"""Per-patient signal missingness and per-signal summary tables.

Notebook:
    from scr.signal_missingness import scan_missingness, plot_missingness
    df = scan_missingness()
    tables = plot_missingness(df)

Requires: pandas (IPython for notebook display). CSVs are read in chunks; source files are unchanged.
"""
from pathlib import Path

import pandas as pd

SIGNALS = ('BVP', 'HR', 'IBI', 'EDA', 'TEMP', 'ACC_X', 'ACC_Y', 'ACC_Z')
DEFAULT_FOLDER = Path(__file__).resolve().parents[1] / 'data' / 'data_64Hz'
RESULT_COLUMNS = ['patient_id', 'column', 'missing_pct', 'missing_count',
                  'total_rows', 'column_present', 'file']


def file_missingness(csv_path, *, signals=SIGNALS, chunksize=200_000):
    """Return one dictionary per signal for ONE CSV (a list of dictionaries).

    patient_id is extracted from the filename before the first underscore.
    Missing = pandas default CSV missing tokens plus whitespace-only strings.
    Infinity, zero and physiologically implausible values are not counted as
    missing. An absent signal column has column_present=False and missing_pct=None,
    so it is distinguishable from a present column containing 100% missing values.
    Empty files with a header have undefined percentages (None).
    """
    path = Path(csv_path)
    if not path.is_file() or path.suffix.lower() != '.csv':
        raise ValueError(f'Expected one existing CSV: {path}')
    if chunksize < 1:
        raise ValueError('chunksize must be positive')
    signals = tuple(dict.fromkeys(signals))
    if not signals:
        raise ValueError('Provide at least one signal column')
    header = pd.read_csv(path, nrows=0).columns
    present = [s for s in signals if s in header]
    counts = dict.fromkeys(signals, 0)
    total = 0
    # Read one fallback column to count rows even when all requested signals are absent.
    usecols = present or list(header[:1])
    for chunk in pd.read_csv(path, usecols=usecols, chunksize=chunksize):
        total += len(chunk)
        for signal in present:
            series = chunk[signal]
            mask = series.isna()
            if pd.api.types.is_object_dtype(series.dtype) or pd.api.types.is_string_dtype(series.dtype):
                mask = mask | series.astype('string').str.fullmatch(r'\s*', na=False)
            counts[signal] += int(mask.sum())
    return [dict(patient_id=path.stem.split('_')[0], column=s,
                 missing_pct=100 * counts[s] / total if s in present and total else None,
                 missing_count=counts[s] if s in present else None,
                 total_rows=total, column_present=s in present, file=path.name)
            for s in signals]


def scan_missingness(folder=DEFAULT_FOLDER, *, signals=SIGNALS, chunksize=200_000,
                     progress=True):
    """Scan CSV files sequentially, returning one row per patient/signal.

    Any read error stops the scan with the filename in the exception; files are
    never silently omitted. Only files directly within folder are considered.
    """
    files = sorted(Path(folder).glob('*.csv'))
    if not files:
        raise ValueError(f'No CSV files found in {folder}')
    signals = tuple(signals)
    records = []
    for i, path in enumerate(files, 1):
        if progress:
            print(f'[{i}/{len(files)}] {path.name}', flush=True)
        try:
            records.extend(file_missingness(path, signals=signals, chunksize=chunksize))
        except Exception as exc:
            raise RuntimeError(f'Could not process {path}: {exc}') from exc
    return pd.DataFrame(records, columns=RESULT_COLUMNS)


def plot_missingness(df, *, show=True):
    """Return a dictionary of per-signal DataFrames; optionally display them.

    Only patients with missing_pct > 0 and a present signal column are included.
    Each table is sorted by descending missing percentage, then patient ID.
    Signals with no missing values have an empty table. The historical function
    name is retained for notebook compatibility; no Plotly dependency is needed.
    Input df is not modified. Returned percentages retain their full precision.
    """
    columns = ['column', 'patient_id', 'missing_pct', 'missing_count']
    valid = df.loc[
        df['column_present'] & df['missing_pct'].notna() & (df['missing_pct'] > 0)
    ]
    tables = {}
    for signal in df['column'].dropna().unique():
        table = (
            valid.loc[valid['column'] == signal, columns]
            .sort_values(['missing_pct', 'patient_id'], ascending=[False, True])
            .reset_index(drop=True)
            .copy()
        )
        table['missing_count'] = table['missing_count'].astype('Int64')
        tables[signal] = table

    if show:
        try:
            from IPython.display import display, Markdown
        except ImportError:
            for signal, table in tables.items():
                print(f'\n{signal}\n{table.to_string(index=False)}')
        else:
            with pd.option_context('display.max_rows', None):
                for signal, table in tables.items():
                    display(Markdown(f'**{signal}**'), table)
    return tables


def ibi_missingness_by_stage(df, folder=DEFAULT_FOLDER, *, chunksize=200_000,
                             show=True, progress=True):
    """Return IBI missing percentages within W, P, R, N1, N2 and N3.

    Selects patients/files with IBI missing_pct > 0 from scan_missingness(df).
    For each stage: 100 * missing IBI rows / all rows in that stage.
    Missing tokens follow file_missingness (including whitespace-only strings).
    Absent stages produce NaN, not zero. Missing/other stage labels are excluded
    from the six stage-specific denominators. Reads only IBI and Sleep_Stage,
    in chunks; does not alter the source CSVs or the input DataFrame.
    """
    if chunksize < 1:
        raise ValueError('chunksize must be positive')
    stages = ('W', 'P', 'R', 'N1', 'N2', 'N3')
    columns = ['patient_id', *[f'IBI_missing_pct_{s}' for s in stages]]
    selected = (
        df.loc[(df['column'] == 'IBI') & df['column_present']
               & df['missing_pct'].notna() & (df['missing_pct'] > 0),
               ['patient_id', 'file']]
        .drop_duplicates()
        .sort_values('patient_id')
    )
    if selected['patient_id'].duplicated().any():
        raise ValueError('Expected one IBI file per patient; multiple files found')
    records = []
    for i, entry in enumerate(selected.itertuples(index=False), 1):
        path = Path(folder) / entry.file
        if progress:
            print(f'[{i}/{len(selected)}] {path.name}', flush=True)
        totals = pd.Series(0, index=stages, dtype='int64')
        missing_counts = totals.copy()
        try:
            for chunk in pd.read_csv(path, usecols=['IBI', 'Sleep_Stage'],
                                     chunksize=chunksize):
                stage = chunk['Sleep_Stage'].astype('string').str.strip()
                ibi = chunk['IBI']
                missing = ibi.isna()
                if pd.api.types.is_object_dtype(ibi.dtype) or pd.api.types.is_string_dtype(ibi.dtype):
                    missing = missing | ibi.astype('string').str.fullmatch(r'\s*', na=False)
                totals += stage.value_counts().reindex(stages, fill_value=0)
                missing_counts += stage.loc[missing].value_counts().reindex(stages, fill_value=0)
        except Exception as exc:
            raise RuntimeError(f'Could not process {path}: {exc}') from exc
        record = {'patient_id': entry.patient_id}
        for s in stages:
            record[f'IBI_missing_pct_{s}'] = (
                100 * missing_counts[s] / totals[s] if totals[s] else float('nan')
            )
        records.append(record)
    table = pd.DataFrame(records, columns=columns)
    if show:
        try:
            from IPython.display import display
        except ImportError:
            print(table.to_string(index=False))
        else:
            with pd.option_context('display.max_rows', None, 'display.max_columns', None):
                display(table)
    return table
