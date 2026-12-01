"""Paths and dataset-wide constants."""
from pathlib import Path

# Paths are resolved from this file, so they work whatever folder a notebook is run from.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "dreamt-dataset-for-real-time-sleep-stage-estimation-using-multisensor-wearable-technology-2.2.0"
CACHE_DIR = PROJECT_ROOT / "cache"

# Raw data folders: "64Hz" = wearable only, "100Hz" = PSG + wearable
SOURCES = {
    "64Hz": {"folder": "data_64Hz", "suffix": "_whole_df.csv", "fs": 64},
    "100Hz": {"folder": "data_100Hz", "suffix": "_PSG_df.csv", "fs": 100},
}

EPOCH_S = 30  # sleep stages are scored in 30 s epochs
STAGES = ["W", "N1", "N2", "N3", "R"]
SLEEP_STAGES = ["N1", "N2", "N3", "R"]
EVENT_COLS = ["Obstructive_Apnea", "Central_Apnea", "Hypopnea", "Multiple_Events"]
WEARABLE_COLS = ["BVP", "ACC_X", "ACC_Y", "ACC_Z", "TEMP", "EDA", "HR", "IBI"]

# Apnea severity by AHI (events per hour of sleep): [0, 5) normal, [5, 15) mild, [15, 30) moderate, >= 30 severe
SEVERITY_CUTS = [5, 15, 30]
SEVERITY_ORDER = ["Normal (<5)", "Mild (5-15)", "Moderate (15-30)", "Severe (>=30)"]
