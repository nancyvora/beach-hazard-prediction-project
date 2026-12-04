"""Download the raw CSV and save a slimmed, cleaned long-format parquet.

Output: data/processed/results.parquet
    one row per (station, sample date, bacteria parameter) measurement.

Usage: python -m src.ingest
"""
import sys
import time

import numpy as np
import pandas as pd
import requests

from src import config

CHUNK_ROWS = 250_000

# Qualifier -> how to interpret the numeric Result
#   exact : value is the measurement
#   below : true value is <= Result (under detection limit)
#   above : true value is >= Result (over upper counting limit)
QUALIFIER_MAP = {
    "=": "exact",
    "E": "exact",    # estimated
    "P": "exact",    # presumptive
    "<": "below",
    "<=": "below",
    "ND": "below",   # not detected
    ">": "above",
    ">=": "above",
    "TNC": "above",  # too numerous to count
}
VALID_UNITS = {"CFU/100ml", "MPN/100ml"}  # drop qPCR "Copies/100ml"

RENAME = {
    "SampleDate": "sample_date",
    "Parameter": "parameter",
    "Qualifier": "qualifier",
    "Result": "result",
    "Unit": "unit",
    "SampleType": "sample_type",
    "Station_id": "station_id",
    "Station_Name": "station_name",
    "BeachName_id": "beach_id",
    "Beach_Name": "beach_name",
    "CountyName": "county",
    "Station_UpperLat": "lat",
    "Station_UpperLon": "lon",
    "BeachType": "beach_type",
    "WaterBodyClass": "water_body_class",
    "WaterBodyType": "water_body_type",
    "AB411Beach": "ab411_beach",
    "Regional Board Number": "regional_board",
}


def _remote_size() -> int:
    """Total file size, read from a 1-byte ranged request (HEAD is not allowed)."""
    with requests.get(config.RAW_CSV_URL, headers={"Range": "bytes=0-0"},
                      stream=True, timeout=60) as r:
        r.raise_for_status()
        return int(r.headers["Content-Range"].rsplit("/", 1)[1])


def download_raw(force: bool = False, max_retries: int = 20) -> None:
    """Stream the ~1.75 GB CSV to data/raw/.

    The server sometimes drops long connections, so the download resumes from
    the partial .part file with HTTP Range requests and retries on failure.
    Skips entirely if the complete file is already present.
    """
    dest = config.RAW_CSV
    tmp = dest.with_suffix(".part")
    dest.parent.mkdir(parents=True, exist_ok=True)

    total = _remote_size()
    if dest.exists() and not force and dest.stat().st_size == total:
        print(f"Raw CSV already present ({total / 1e9:.2f} GB), skipping download.")
        return
    if force and tmp.exists():
        tmp.unlink()

    t0 = time.time()
    for attempt in range(1, max_retries + 1):
        done = tmp.stat().st_size if tmp.exists() else 0
        if done >= total:
            break
        print(f"Attempt {attempt}: resuming at {done / 1e9:.2f} of {total / 1e9:.2f} GB", flush=True)
        try:
            # Each request follows a fresh short-lived signed redirect URL.
            with requests.get(config.RAW_CSV_URL, headers={"Range": f"bytes={done}-"},
                              stream=True, timeout=60) as r:
                r.raise_for_status()
                if r.status_code != 206:
                    sys.exit(f"Server ignored the Range request (HTTP {r.status_code}).")
                last = 0.0
                with open(tmp, "ab") as f:
                    for block in r.iter_content(chunk_size=1 << 20):
                        f.write(block)
                        done += len(block)
                        if time.time() - last > 10:
                            last = time.time()
                            print(f"  downloaded {done / 1e9:.2f} GB "
                                  f"({100 * done / total:5.1f}%)", flush=True)
        except (requests.ConnectionError, requests.exceptions.ChunkedEncodingError,
                requests.Timeout) as e:
            print(f"  connection dropped: {type(e).__name__}; retrying in 5s", flush=True)
            time.sleep(5)

    size = tmp.stat().st_size if tmp.exists() else 0
    if size != total:
        sys.exit(f"Download incomplete after {max_retries} attempts: {size} of {total} bytes")
    tmp.replace(dest)
    print(f"Saved {dest} ({total / 1e9:.2f} GB) in {time.time() - t0:.0f}s")


def clean_chunk(df: pd.DataFrame, counts: dict) -> pd.DataFrame:
    """Apply filters to one chunk, tallying rows dropped at each step."""

    def step(name: str, mask: pd.Series) -> pd.DataFrame:
        # NA (e.g. a non-numeric result read as pandas "string") means "drop" and
        # must be counted too, otherwise rows in - rows dropped != rows out
        mask = mask.fillna(False).astype(bool)
        counts[name] = counts.get(name, 0) + int((~mask).sum())
        return df[mask]

    counts["raw"] = counts.get("raw", 0) + len(df)
    df = df.rename(columns=RENAME)

    df["sample_date"] = pd.to_datetime(df["sample_date"], errors="coerce")
    today = pd.Timestamp.today().normalize()
    df = step("bad_or_old_date", df["sample_date"].between(config.MIN_DATE, today))
    df = step("not_routine_result", df["sample_type"].eq("Results"))
    df = step("unsupported_unit", df["unit"].isin(VALID_UNITS))

    df = df.assign(censor=df["qualifier"].str.strip().map(QUALIFIER_MAP))
    df = step("unusable_qualifier", df["censor"].notna())

    df = df.assign(result=pd.to_numeric(df["result"], errors="coerce"))
    df = step("missing_or_negative_result", df["result"].ge(0))

    df = df.drop(columns=["sample_type"])
    df["log10_result"] = np.log10(df["result"].clip(lower=1))
    return df


def build_results_table() -> pd.DataFrame:
    """Read the raw CSV in chunks, clean it, and write config.RESULTS_PARQUET."""
    counts: dict = {}
    parts = []
    reader = pd.read_csv(
        config.RAW_CSV,
        usecols=config.KEEP_COLUMNS,
        dtype={"Qualifier": "string", "Result": "string"},
        chunksize=CHUNK_ROWS,
        low_memory=False,
    )
    for i, chunk in enumerate(reader, 1):
        parts.append(clean_chunk(chunk, counts))
        print(f"  chunk {i}: {counts['raw']:,} rows read", flush=True)

    df = pd.concat(parts, ignore_index=True)
    before = len(df)
    df = df.drop_duplicates()
    counts["exact_duplicate"] = before - len(df)

    for col in ["parameter", "unit", "censor", "qualifier", "county", "beach_type",
                "water_body_class", "water_body_type", "ab411_beach"]:
        df[col] = df[col].astype("category")
    df = df.sort_values(["station_id", "sample_date", "parameter"]).reset_index(drop=True)

    config.RESULTS_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(config.RESULTS_PARQUET, index=False)

    print("\nRows dropped by step:")
    for k, v in counts.items():
        if k != "raw":
            print(f"  {k:<28}{v:>12,}")
    print(f"  {'raw rows':<28}{counts['raw']:>12,}")
    print(f"  {'kept rows':<28}{len(df):>12,}")
    print(f"\nSaved {config.RESULTS_PARQUET}")
    print(f"Date range: {df['sample_date'].min().date()} to {df['sample_date'].max().date()}")
    print(f"Stations: {df['station_id'].nunique():,}  Beaches: {df['beach_id'].nunique():,}")
    print("\nRows per parameter:")
    print(df["parameter"].value_counts().to_string())
    return df


if __name__ == "__main__":
    download_raw()
    build_results_table()
