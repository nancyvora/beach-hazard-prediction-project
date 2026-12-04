"""Deterministic inputs for the offline smoke test and scaling benchmark."""

from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from src import config


@contextmanager
def fixture_paths(root: Path):
    """Route pipeline files into an isolated directory."""
    raw = root / "raw"
    processed = root / "processed"
    external = root / "external"
    figures = root / "figures"
    models = root / "models"
    for directory in (raw, processed, external, figures, models):
        directory.mkdir(parents=True, exist_ok=True)
    with patch.multiple(
        config,
        DATA_RAW=raw,
        DATA_PROCESSED=processed,
        DATA_EXTERNAL=external,
        FIGURES=figures,
        MODELS=models,
        RAW_CSV=raw / "results.csv",
        RESULTS_PARQUET=processed / "results.parquet",
        STATION_DAY_PARQUET=processed / "station_day.parquet",
        STATIONS_PARQUET=processed / "stations.parquet",
        RAINFALL_PARQUET=external / "rainfall.parquet",
        STATION_CELLS_PARQUET=external / "station_cells.parquet",
        FEATURES_PARQUET=processed / "features.parquet",
        MODEL_PATH=models / "model.joblib",
        METRICS_PATH=root / "metrics.json",
    ):
        yield


def write_inputs(
    raw_rows: int,
    station_count: int,
    cell_count: int,
    beach_size: int,
    raw_columns: int = 93,
) -> None:
    """Write four-indicator CSV rows and daily rain using seed 42 and fixed dates."""
    rng = np.random.default_rng(42)
    lab_start = pd.Timestamp("2000-01-01")
    lab_end = pd.Timestamp("2026-03-05")
    dates = pd.date_range(lab_start - pd.Timedelta(days=40), lab_end)
    station_ids = np.arange(1, station_count + 1)
    cell_idx = np.arange(station_count) % cell_count
    cells = pd.DataFrame(
        {
            "station_id": station_ids,
            "cell_id": cell_idx.astype(str),
            "cell_lat": 32.5 + cell_idx * 0.08,
            "cell_lon": -117.2 - cell_idx * 0.09,
        }
    )
    cells.to_parquet(config.STATION_CELLS_PARQUET, index=False)

    intensity = rng.gamma(1.4, 4, size=(cell_count, len(dates)))
    wet = rng.random(intensity.shape) < np.where(
        dates.month.isin([11, 12, 1, 2, 3]), 0.32, 0.07
    )
    rain = np.round(np.where(wet, intensity, 0), 2)
    pd.DataFrame(
        {
            "cell_id": np.repeat(np.arange(cell_count).astype(str), len(dates)),
            "date": np.tile(dates, cell_count),
            "precip_mm": rain.ravel(),
        }
    ).to_parquet(config.RAINFALL_PARQUET, index=False)

    # Assign each station visits across the same time span without duplicate days.
    # Phase offsets spread visits across nearby days and keep all stations active.
    visit_count = (raw_rows + 3) // 4
    visit = np.arange(visit_count)
    station_index = visit % station_count
    cycle_count = (visit_count + station_count - 1) // station_count
    lab_days = (lab_end - lab_start).days
    visit_offset = np.linspace(0, lab_days - 7, num=cycle_count, dtype=int)
    visit_days = visit_offset[visit // station_count] + station_index % 7
    recent_rain = rain[cell_idx[station_index], visit_days + 39]
    contamination = (
        rng.lognormal(-0.65, 0.95, visit_count)
        * (1 + recent_rain / 9)
        * (0.65 + (station_index % 11) * 0.085)
    )
    levels = np.maximum(
        0,
        (
            contamination[:, None]
            * rng.lognormal(0, 0.45, (visit_count, 4))
            * [4300, 205, 140, 57]
        ).round(),
    ).ravel()[:raw_rows]
    sid = np.repeat(station_ids[station_index], 4)[:raw_rows]
    cell = np.repeat(cell_idx[station_index], 4)[:raw_rows]
    beach_id = (sid - 1) // beach_size + 1
    day = np.repeat(lab_start + pd.to_timedelta(visit_days, unit="D"), 4)[:raw_rows]
    qualifier = np.where(levels < 15, "<", np.where(levels > 4000, ">", "="))
    unit = np.where(rng.random(raw_rows) < 0.03, "Copies/100ml", "MPN/100ml")
    sample_type = np.where(rng.random(raw_rows) < 0.06, "Duplicate", "Results")
    values = {
        "SampleDate": day,
        "Parameter": np.tile(list(config.THRESHOLDS), visit_count)[:raw_rows],
        "Qualifier": qualifier,
        "Result": levels,
        "Unit": unit,
        "SampleType": sample_type,
        "Station_id": sid,
        "Station_Name": [f"Station {i:04}" for i in sid],
        "BeachName_id": beach_id,
        "Beach_Name": [f"Fixture Beach {i:03}" for i in beach_id],
        "CountyName": np.array(["Orange", "San Diego", "Los Angeles", "Santa Barbara"])[
            sid % 4
        ],
        "Station_UpperLat": 32.5 + cell * 0.08,
        "Station_UpperLon": -117.2 - cell * 0.09,
        "BeachType": "Ocean",
        "WaterBodyClass": "Coastal",
        "WaterBodyType": np.where(sid % 3 == 0, "Bay", "Ocean"),
        "AB411Beach": "Yes",
        "Regional Board Number": 4 + sid % 3,
    }
    # Simulate the raw CSV width without keeping unused columns in memory for the whole file.
    for start in range(0, raw_rows, 100_000):
        end = min(raw_rows, start + 100_000)
        chunk = pd.DataFrame(
            {
                name: value if isinstance(value, str) else value[start:end]
                for name, value in values.items()
            }
        )
        extra = pd.DataFrame(
            0,
            index=chunk.index,
            columns=[f"Unused_{i}" for i in range(raw_columns - len(values))],
            dtype="int8",
        )
        pd.concat([chunk, extra], axis=1).to_csv(
            config.RAW_CSV,
            index=False,
            header=start == 0,
            mode="w" if start == 0 else "a",
        )
