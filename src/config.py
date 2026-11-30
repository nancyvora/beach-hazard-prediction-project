"""Shared paths and constants for the project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
DATA_EXTERNAL = ROOT / "data" / "external"
MODELS = ROOT / "models"
FIGURES = ROOT / "reports" / "figures"

# Source: CA State Water Board - Beach Water Quality Monitoring Results (Bacteria)
RESOURCE_ID = "7bd961cf-abe4-433b-8033-378161237ff3"
RAW_CSV_URL = (
    "https://publish.data.ca.gov/dataset/b9c8ce91-40ff-4ad3-8164-bc17c46afb44/"
    "resource/7bd961cf-abe4-433b-8033-378161237ff3/download/beach-monitoring-results.csv"
)
RAW_CSV = DATA_RAW / "beach-monitoring-results.csv"
RESULTS_PARQUET = DATA_PROCESSED / "results.parquet"          # cleaned long table
STATION_DAY_PARQUET = DATA_PROCESSED / "station_day.parquet"  # one row per station/date + label
STATIONS_PARQUET = DATA_PROCESSED / "stations.parquet"        # one row per station (static info)
RAINFALL_PARQUET = DATA_EXTERNAL / "rainfall.parquet"          # cell_id, date, precip_mm
STATION_CELLS_PARQUET = DATA_EXTERNAL / "station_cells.parquet" # station_id -> cell_id
RAIN_CELL_CACHE = DATA_EXTERNAL / "rain_cells"                  # one file per cell (resumable)
RAIN_GRID_DEG = 0.25  # ERA5 resolution; groups nearby stations into one weather request
RAIN_START = "1999-12-01"  # a month before MIN_DATE so 7/30-day windows are complete
FEATURES_PARQUET = DATA_PROCESSED / "features.parquet"
MODEL_PATH = MODELS / "model.joblib"
METRICS_PATH = ROOT / "reports" / "metrics.json"

# Decision threshold, chosen on the validation years:
#   "max_f1"        -> best balance of precision and recall (F1 score)
#   "target_recall" -> highest cut-off that still catches TARGET_RECALL of exceedances
THRESHOLD_RULE = "max_f1"
TARGET_RECALL = 0.70

# Columns kept from the 95-column raw file
KEEP_COLUMNS = [
    "SampleDate", "Parameter", "Qualifier", "Result", "Unit", "SampleType",
    "Station_id", "Station_Name", "BeachName_id", "Beach_Name", "CountyName",
    "Station_UpperLat", "Station_UpperLon", "BeachType", "WaterBodyClass",
    "WaterBodyType", "AB411Beach", "Regional Board Number",
]

# AB 411 single-sample standards (17 CCR 7958), per 100 mL. Verify before final use.
THRESHOLDS = {
    "Total Coliforms": 10_000,
    "Fecal Coliforms": 400,
    "E. Coli": 400,
    "Enterococcus": 104,
}
TC_RATIO_THRESHOLD = 1_000  # total coliform limit when fecal/total ratio > 0.1
FC_TC_RATIO = 0.1

# Feature settings
LAB_LAG_DAYS = 2        # a sample's lab result is only known this many days after sampling
PRIOR_STRENGTH = 10     # smoothing (in samples) for a station's historical exceedance rate
WET_DAY_MM = 2.5        # a day with at least this much rain counts as "rain" (~0.1 inch)

# Data filtering and time-based split boundaries
MIN_DATE = "2000-01-01"
TRAIN_END = "2021-12-31"
VALID_END = "2023-12-31"
