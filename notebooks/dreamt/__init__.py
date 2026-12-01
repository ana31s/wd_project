"""Shared helpers for the DREAMT notebooks.

Modules
-------
config  : paths and dataset constants (stages, sampling rates, severity cut-offs)
data    : loading participant info, 30 s epoch tables and raw signals, with on-disk caching
sleep   : sleep summary measures (TST, SE, WASO, ...) and stage transitions
stats   : small statistics helpers
plots   : shared colours, matplotlib style and reusable plot helpers

Caching
-------
Anything slow to compute is written to ``cache/`` as Parquet the first time it is requested and read back
on later calls, from any notebook and across VS Code / kernel restarts. Cached file names include a version
number (e.g. ``epochs_64Hz_v1.parquet``); bump the version in ``data.py`` when the processing logic changes
so the cache is rebuilt instead of silently reusing stale results. Pass ``rebuild=True`` to force a rebuild.
"""
