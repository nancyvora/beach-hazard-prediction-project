"""Fetch daily rainfall per station location from the Open-Meteo historical archive.

Stations are grouped into RAIN_GRID_DEG grid cells (0.25 deg ~ 25 km, the ERA5
resolution) so one request covers all nearby stations. Each cell is requested at
the mean location of its stations (keeps the point on the coast, not out at sea).

Open-Meteo's free tier is rate limited (~600 cost units/min, ~5,000/hour, and a
26-year daily series costs ~68 units), so requests are paced and each cell is
cached to disk; re-running resumes where it stopped.

Outputs
  data/external/station_cells.parquet  station_id -> cell_id, cell_lat, cell_lon
  data/external/rainfall.parquet       cell_id, date, precip_mm

Usage: python -m src.weather
"""
import time

import pandas as pd
import requests

from src import config

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
TIMEZONE = "America/Los_Angeles"
SECONDS_BETWEEN_REQUESTS = 9  # ~7 requests/min * ~68 units = under the 600/min limit


def assign_cells() -> pd.DataFrame:
    """Map every station to a grid cell, filling missing coordinates from the
    station's beach, then its county."""
    s = pd.read_parquet(config.STATIONS_PARQUET)
    for key in ["beach_id", "county"]:
        for c in ["lat", "lon"]:
            s[c] = s[c].fillna(s.groupby(key, observed=True)[c].transform("mean"))
    missing = s["lat"].isna().sum()
    if missing:
        print(f"Warning: {missing} stations still have no coordinates; skipped.")
    s = s.dropna(subset=["lat", "lon"])

    g = config.RAIN_GRID_DEG
    s["cell_id"] = (
        (s["lat"] / g).round().astype(int).astype(str) + "_"
        + (s["lon"] / g).round().astype(int).astype(str)
    )
    centroids = s.groupby("cell_id")[["lat", "lon"]].mean().round(4)
    centroids.columns = ["cell_lat", "cell_lon"]
    return s[["station_id", "cell_id"]].merge(centroids, on="cell_id")


def fetch_cell(lat: float, lon: float, start: str, end: str) -> pd.DataFrame:
    params = {
        "latitude": lat, "longitude": lon, "start_date": start, "end_date": end,
        "daily": "precipitation_sum", "timezone": TIMEZONE,
    }
    for attempt in range(6):
        r = requests.get(ARCHIVE_URL, params=params, timeout=120)
        if r.status_code == 429:  # rate limited: wait for the window to reset
            wait = 60 * (attempt + 1)
            print(f"    rate limited, waiting {wait}s", flush=True)
            time.sleep(wait)
            continue
        r.raise_for_status()
        d = r.json()["daily"]
        return pd.DataFrame({
            "date": pd.to_datetime(d["time"]),
            "precip_mm": pd.to_numeric(pd.Series(d["precipitation_sum"]), errors="coerce"),
        })
    raise RuntimeError(f"Gave up after repeated rate limiting at ({lat}, {lon})")


def fetch_rainfall() -> pd.DataFrame:
    cells = assign_cells()
    cells.to_parquet(config.STATION_CELLS_PARQUET, index=False)
    unique = cells.drop_duplicates("cell_id")[["cell_id", "cell_lat", "cell_lon"]]
    print(f"{len(cells)} stations -> {len(unique)} grid cells")

    # ERA5 archive lags real time by ~5 days
    end = (pd.Timestamp.today().normalize() - pd.Timedelta(days=7)).strftime("%Y-%m-%d")
    config.RAIN_CELL_CACHE.mkdir(parents=True, exist_ok=True)

    for i, row in enumerate(unique.itertuples(), 1):
        path = config.RAIN_CELL_CACHE / f"{row.cell_id}.parquet"
        if path.exists():
            continue
        df = fetch_cell(row.cell_lat, row.cell_lon, config.RAIN_START, end)
        df.insert(0, "cell_id", row.cell_id)
        df.to_parquet(path, index=False)
        print(f"  [{i}/{len(unique)}] {row.cell_id}: {len(df):,} days, "
              f"{df['precip_mm'].isna().sum()} missing", flush=True)
        time.sleep(SECONDS_BETWEEN_REQUESTS)

    rain = pd.concat(
        [pd.read_parquet(config.RAIN_CELL_CACHE / f"{c}.parquet") for c in unique["cell_id"]],
        ignore_index=True,
    )
    rain.to_parquet(config.RAINFALL_PARQUET, index=False)
    print(f"\nSaved {config.RAINFALL_PARQUET} ({len(rain):,} rows, "
          f"{rain['date'].min().date()} to {rain['date'].max().date()})")
    return rain


def fetch_forecast(lat: float, lon: float, past_days: int = 7) -> pd.DataFrame:
    """Recent + forecast daily rain for one location (used by the API at serving time)."""
    params = {
        "latitude": lat, "longitude": lon, "daily": "precipitation_sum",
        "timezone": TIMEZONE, "past_days": past_days, "forecast_days": 3,
    }
    r = requests.get(FORECAST_URL, params=params, timeout=30)
    r.raise_for_status()
    d = r.json()["daily"]
    return pd.DataFrame({"date": pd.to_datetime(d["time"]), "precip_mm": d["precipitation_sum"]})


LIVE_TIMEOUT = (6, 30)  # (connect, read) seconds: fail fast when a host is unreachable


def fetch_forecast_many(points: pd.DataFrame, past_days: int = 92) -> pd.DataFrame:
    """Recent + forecast daily rain for many locations in ONE request.

    points: DataFrame with columns cell_id, cell_lat, cell_lon
    returns: cell_id, date, precip_mm
    """
    params = {
        "latitude": ",".join(str(v) for v in points["cell_lat"]),
        "longitude": ",".join(str(v) for v in points["cell_lon"]),
        "daily": "precipitation_sum", "timezone": TIMEZONE,
        "past_days": past_days, "forecast_days": 3,
    }
    return _many(FORECAST_URL, params, points)


def fetch_archive_many(points: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    """Recent observed rain from the ARCHIVE server (fallback when the forecast
    server is unreachable). Has data up to about today, but no future days."""
    params = {
        "latitude": ",".join(str(v) for v in points["cell_lat"]),
        "longitude": ",".join(str(v) for v in points["cell_lon"]),
        "daily": "precipitation_sum", "timezone": TIMEZONE,
        "start_date": start, "end_date": end,
    }
    return _many(ARCHIVE_URL, params, points)


def _many(url: str, params: dict, points: pd.DataFrame) -> pd.DataFrame:
    r = requests.get(url, params=params, timeout=LIVE_TIMEOUT)
    r.raise_for_status()
    data = r.json()
    data = data if isinstance(data, list) else [data]
    frames = []
    for cell_id, d in zip(points["cell_id"], data):
        frames.append(pd.DataFrame({
            "cell_id": cell_id,
            "date": pd.to_datetime(d["daily"]["time"]),
            "precip_mm": pd.to_numeric(pd.Series(d["daily"]["precipitation_sum"]), errors="coerce"),
        }))
    return pd.concat(frames, ignore_index=True)


if __name__ == "__main__":
    fetch_rainfall()
