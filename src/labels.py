"""Pivot results to one row per station/date and compute the exceedance label.

Outputs
  data/processed/station_day.parquet  one row per (station_id, sample_date):
      tc, fc, ec, ent                 measured value per parameter (NaN = not measured)
      *_censor                        exact / below / above
      *_exceed, tc_ratio_exceed       which AB 411 rule was broken
      n_params                        how many parameters were measured that day
      exceed                          TARGET: 1 if any rule broken, else 0
  data/processed/stations.parquet     one row per station with static attributes

Label rules (AB 411 single-sample standards, config.THRESHOLDS):
  - a parameter exceeds when value > threshold and the value is not a "<" (below) result
  - total coliform also exceeds when TC > 1,000 and fecal(or E. coli)/TC > 0.1

Usage: python -m src.labels
"""
import numpy as np
import pandas as pd

from src import config

PARAM_COLS = {
    "Total Coliforms": "tc",
    "Fecal Coliforms": "fc",
    "E. Coli": "ec",
    "Enterococcus": "ent",
}
STATIC_COLS = [
    "station_name", "beach_id", "beach_name", "county", "lat", "lon", "beach_type",
    "water_body_class", "water_body_type", "ab411_beach", "regional_board",
]


def load_results() -> pd.DataFrame:
    df = pd.read_parquet(config.RESULTS_PARQUET)
    df["param"] = df["parameter"].astype(str).map(PARAM_COLS)
    df["result"] = df["result"].astype(float)
    df["censor"] = df["censor"].astype(str)
    return df


def build_stations(df: pd.DataFrame) -> pd.DataFrame:
    """Static station info (most common value per station) + sampling summary."""
    static = df.groupby("station_id")[STATIC_COLS].agg(
        lambda s: s.mode().iloc[0] if s.notna().any() else np.nan
    )
    days = df.groupby("station_id")["sample_date"].agg(
        first_sample="min", last_sample="max", n_sample_days="nunique"
    )
    return static.join(days).reset_index()


def pivot_station_day(df: pd.DataFrame) -> pd.DataFrame:
    """One row per station/date. If a parameter was measured more than once that
    day, keep the highest value (the conservative choice for public health)."""
    df = (
        df.sort_values("result")
        .drop_duplicates(["station_id", "sample_date", "param"], keep="last")
    )
    idx = ["station_id", "sample_date"]
    values = df.pivot(index=idx, columns="param", values="result")
    censor = df.pivot(index=idx, columns="param", values="censor").add_suffix("_censor")
    wide = values.join(censor)
    for p in PARAM_COLS.values():  # make sure every column exists
        if p not in wide:
            wide[p] = np.nan
            wide[f"{p}_censor"] = np.nan
    return wide


def add_labels(wide: pd.DataFrame) -> pd.DataFrame:
    def usable(p: str) -> pd.Series:
        """Value, or NaN when it is a '<' result (only an upper bound)."""
        return wide[p].where(wide[f"{p}_censor"] != "below")

    for name, thr in config.THRESHOLDS.items():
        p = PARAM_COLS[name]
        wide[f"{p}_exceed"] = (usable(p) > thr).astype("int8")

    # Total coliform ratio rule: TC > 1,000 and fecal/total > 0.1
    fecal = pd.concat([usable("fc"), usable("ec")], axis=1).max(axis=1)
    tc = usable("tc")
    ratio = fecal / tc.replace(0, np.nan)
    wide["tc_ratio_exceed"] = (
        (tc > config.TC_RATIO_THRESHOLD) & (ratio > config.FC_TC_RATIO)
    ).astype("int8")

    rule_cols = ["tc_exceed", "fc_exceed", "ec_exceed", "ent_exceed", "tc_ratio_exceed"]
    wide["n_params"] = wide[list(PARAM_COLS.values())].notna().sum(axis=1).astype("int8")
    wide["exceed"] = wide[rule_cols].max(axis=1).astype("int8")
    return wide


def build_station_day() -> pd.DataFrame:
    df = load_results()

    stations = build_stations(df)
    stations.to_parquet(config.STATIONS_PARQUET, index=False)

    wide = add_labels(pivot_station_day(df)).reset_index()
    wide = wide.merge(stations[["station_id", "beach_id"]], on="station_id", how="left")
    wide = wide.sort_values(["station_id", "sample_date"]).reset_index(drop=True)
    wide.to_parquet(config.STATION_DAY_PARQUET, index=False)

    # ---- summary ----
    print(f"Saved {config.STATIONS_PARQUET}  ({len(stations):,} stations)")
    print(f"Saved {config.STATION_DAY_PARQUET}  ({len(wide):,} station-days)\n")
    print(f"Overall exceedance rate: {wide['exceed'].mean():.2%} "
          f"({wide['exceed'].sum():,} exceedances)\n")

    print("Station-days broken by each rule:")
    for c in ["tc_exceed", "tc_ratio_exceed", "fc_exceed", "ec_exceed", "ent_exceed"]:
        print(f"  {c:<18}{int(wide[c].sum()):>9,}")

    print("\nParameters measured per station-day:")
    print(wide["n_params"].value_counts().sort_index().to_string())

    by_year = wide.groupby(wide["sample_date"].dt.year)["exceed"].agg(["size", "mean"])
    by_year.columns = ["station_days", "exceed_rate"]
    by_year["exceed_rate"] = (by_year["exceed_rate"] * 100).round(1)
    print("\nBy year (exceed_rate in %):")
    print(by_year.to_string())
    return wide


if __name__ == "__main__":
    build_station_day()
