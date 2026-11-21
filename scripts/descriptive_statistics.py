"""Descriptive summaries for ONE DREAMT data_64Hz CSV, usable from a notebook.

    from scr.descriptive_statistics import summarize_file
    tables = summarize_file('data/data_64Hz/S002_whole_df.csv')
    tables['events']

Only the Python standard library is required for computation. With pandas and
IPython installed, results are returned/displayed as notebook-friendly DataFrames;
otherwise they are lists of dictionaries. Reads in chunks of one row, never
loads a full recording. No preprocessing, interpolation or unit conversion.
Mean/std refer to rows on the distributed grid, not independent native samples.
Exact quantiles are intentionally omitted to keep memory bounded.
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import Counter
from pathlib import Path
from statistics import mean, median, stdev

SIGNALS = ('BVP', 'HR', 'IBI', 'EDA', 'TEMP', 'ACC_X', 'ACC_Y', 'ACC_Z')
EVENTS = ('Obstructive_Apnea', 'Central_Apnea', 'Mixed_Apnea',
          'Hypopnea', 'Multiple_Events')
STAGES = ('P', 'W', 'N1', 'N2', 'N3', 'R', 'Missing')
MISSING = {'', 'nan', 'na', 'n/a', 'null', 'none', 'missing', '<na>'}


def _missing(value):
    return value.strip().lower() in MISSING


class _Moments:
    """Numerically stable streaming mean and sample variance (Welford)."""
    def __init__(self):
        self.n = 0
        self.mean = self.m2 = 0.0
        self.low, self.high = math.inf, -math.inf

    def add(self, x):
        self.n += 1
        delta = x - self.mean
        self.mean += delta / self.n
        self.m2 += delta * (x - self.mean)
        self.low, self.high = min(self.low, x), max(self.high, x)

    def result(self):
        return dict(count=self.n, mean=self.mean if self.n else None,
                    std=math.sqrt(max(0, self.m2) / (self.n - 1)) if self.n > 1 else None,
                    min=self.low if self.n else None, max=self.high if self.n else None)


def summarize_file(csv_path, *, sampling_rate=64.0, display=True):
    """Return summary, signals, missingness, sleep_stages, events, event_intervals.

    Each row represents 1/sampling_rate seconds. Timestamp gaps are excluded
    from covered duration and reported separately; duplicate/backward timestamps
    and intervals shorter than the expected period raise an error. The final
    sample is assigned one nominal period. Time is relative to recording start.

    Event intervals are contiguous runs of label 1, split by zero, missing labels
    or timing gaps. They are annotation runs, not a reconstructed clinical event
    count; adjacent events without a separating label cannot be distinguished.
    Missing annotations never imply absence. Multiple_Events is kept separate
    and is NOT interpreted as Mixed_Apnea. Overlapping event types are not summed
    into a total. Stage percentages use covered duration (including P/W/Missing).
    """
    path = Path(csv_path)
    if not path.is_file() or path.suffix.lower() != '.csv':
        raise ValueError(f'Expected one CSV file: {path}')
    if not math.isfinite(sampling_rate) or sampling_rate <= 0:
        raise ValueError('sampling_rate must be finite and positive')
    dt = 1 / sampling_rate
    stages = Counter()
    intervals = []
    active = {}
    rows = gaps = 0
    gap_seconds = 0.0
    first = previous = None
    with path.open(newline='', encoding='utf-8-sig') as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames or []
        if not {'TIMESTAMP', 'Sleep_Stage'}.issubset(columns):
            raise ValueError('TIMESTAMP and Sleep_Stage are required')
        signals = [s for s in SIGNALS if s in columns]
        events = [e for e in EVENTS if e in columns]
        moments = {s: _Moments() for s in signals}
        missing = Counter()
        invalid = Counter()
        event_known = Counter()
        event_positive = Counter()

        def close(name):
            start, end = active.pop(name)
            intervals.append(dict(event_type=name, start_s=start, end_s=end,
                                  duration_s=end - start))

        for line, row in enumerate(reader, 2):
            if None in row or any(v is None for v in row.values()):
                raise ValueError(f'Malformed CSV row at line {line}')
            try:
                t = float(row['TIMESTAMP'])
            except ValueError as exc:
                raise ValueError(f'Invalid timestamp at line {line}') from exc
            if not math.isfinite(t):
                raise ValueError(f'Non-finite timestamp at line {line}')
            if previous is not None:
                delta = t - previous
                if delta < dt - 1e-6:
                    raise ValueError(f'Timestamp spacing below {dt:g} s at line {line}')
                if delta > dt + 1e-6:
                    gaps += 1
                    gap_seconds += delta - dt
                    for name in list(active):
                        close(name)
            else:
                first = t
            previous = t
            rows += 1
            for name in columns:
                if _missing(row[name]):
                    missing[name] += 1
            for name, accumulator in moments.items():
                if _missing(row[name]):
                    continue
                try:
                    value = float(row[name])
                except ValueError:
                    invalid[name] += 1
                    continue
                if math.isfinite(value):
                    accumulator.add(value)
                else:
                    invalid[name] += 1
            stage = row['Sleep_Stage'].strip()
            stages['Missing' if _missing(stage) else stage] += 1
            for name in events:
                label = row[name]
                if _missing(label):
                    value = None
                else:
                    try:
                        value = float(label)
                    except ValueError as exc:
                        raise ValueError(f'{name}: invalid annotation at line {line}') from exc
                    if value not in (0, 1):
                        raise ValueError(f'{name}: expected 0, 1 or missing at line {line}')
                    event_known[name] += 1
                if value == 1:
                    event_positive[name] += 1
                    start = active[name][0] if name in active else t
                    active[name] = (start, t + dt)
                elif name in active:
                    close(name)
        for name in list(active):
            close(name)
    if not rows:
        raise ValueError('CSV contains no data rows')
    covered = rows * dt
    missing_table = [dict(column=c, missing_count=missing[c],
                          missing_pct=100 * missing[c] / rows,
                          invalid_nonmissing_count=invalid[c],
                          unusable_pct=100 * (missing[c] + invalid[c]) / rows)
                     for c in columns]
    stage_table = [dict(stage=s, duration_s=stages[s] * dt,
                        duration_min=stages[s] * dt / 60,
                        pct_covered=100 * stages[s] / rows)
                   for s in [*STAGES, *sorted(stages.keys() - set(STAGES))]]
    # Additional NREM aggregate is a separate column, avoiding double-counted rows.
    for row in stage_table:
        row['group'] = 'NREM' if row['stage'] in ('N1', 'N2', 'N3') else row['stage']
    event_table = []
    for name in EVENTS:
        durations = [r['duration_s'] for r in intervals if r['event_type'] == name]
        present = name in events
        event_table.append(dict(
            event_type=name, column_present=present,
            n_annotation_runs=len(durations) if present else None,
            total_duration_s=event_positive[name] * dt if present else None,
            total_duration_min=event_positive[name] * dt / 60 if present else None,
            pct_covered=100 * event_positive[name] / rows if present else None,
            annotation_missing_pct=100 * missing[name] / rows if present else None,
            annotated_duration_s=event_known[name] * dt if present else None,
            mean_duration_s=mean(durations) if durations else None,
            median_duration_s=median(durations) if durations else None,
            std_duration_s=stdev(durations) if len(durations) > 1 else None,
            min_duration_s=min(durations) if durations else None,
            max_duration_s=max(durations) if durations else None))
    tables = {
        'summary': [dict(file=path.name, rows=rows, sampling_rate_hz=sampling_rate,
                         start_s=first, end_s=previous + dt,
                         elapsed_duration_s=previous + dt - first,
                         covered_duration_s=covered, covered_duration_h=covered / 3600,
                         timestamp_gap_count=gaps, timestamp_gap_duration_s=gap_seconds,
                         nrem_duration_min=sum(stages[s] for s in ('N1', 'N2', 'N3')) * dt / 60)],
        'signals': [dict(signal=s, **m.result()) for s, m in moments.items()],
        'missingness': missing_table, 'sleep_stages': stage_table,
        'events': event_table,
        'event_intervals': sorted(intervals, key=lambda r: (r['start_s'], r['event_type'])),
    }
    try:
        import pandas as pd
    except ImportError:
        if display:
            for name, table in tables.items():
                if name != 'event_intervals':
                    print(f'\n{name}\n', *table, sep='\n')
    else:
        tables = {name: pd.DataFrame(table) for name, table in tables.items()}
        if tables['event_intervals'].empty:
            tables['event_intervals'] = pd.DataFrame(columns=['event_type', 'start_s', 'end_s', 'duration_s'])
        if display:
            try:
                from IPython.display import display as show, Markdown
            except ImportError:
                for name, table in tables.items():
                    if name != 'event_intervals':
                        print(f'\n{name}\n{table.to_string(index=False)}')
            else:
                for name, table in tables.items():
                    if name != 'event_intervals':
                        show(Markdown(f'**{name}**'), table.round(4))
    return tables


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv_path')
    args = parser.parse_args()
    summarize_file(args.csv_path)
