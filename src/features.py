"""Build leakage-safe features for each station-day.

Prediction setting: on day D, estimate whether a sample taken at station S on day D
will exceed AB 411 standards, using only information available on the morning of D.

Leakage rules
  * Station history uses only samples whose lab results are back, i.e. taken on or
    before D - LAB_LAG_DAYS (results take 24-48 h). Yesterday's result is unknown.
  * Rain uses days D-1 and earlier (no same-day rain).
  * The station's historical exceedance rate is computed causally (expanding window
    over known past samples), so it never sees the day being predicted.

Feature groups
  history  : last known result per parameter, last known exceedance, rolling and
             long-run station exceedance rates, days since last exceedance
  sampling : days since the previous visit (date known even before results are)
  rain     : prior 1/3/7/30-day totals, max day in prior 3, days since last wet day
  calendar : month, day-of-year (sin/cos), day of week
  static   : county, water body class/type, regional board, lat/lon

Output: data/processed/features.parquet  (keys, split, target, FEATURE_COLS)

Usage: python -m src.features
"""
import numpy as np
import pandas as pd

from src import config

HISTORY_COLS = [
    "last_exceed", "last_tc_log", "last_fc_log", "last_ec_log", "last_ent_log",
    "last_n_params", "days_since_last_result", "hist_n_samples", "hist_exceed_rate",
    "roll5_exceed_rate", "exceed_365d", "days_since_last_exceed",
    # added after experiments (src/experiments.py): +0.005 cross-validated PR-AUC
    "ent_mean3", "ent_max3", "wet_exceed_rate", "n_wet_samples",
]
WET_SAMPLE_RAIN_3D_MM = 10  # a past sample counts as "after rain" above this 3-day total
SAMPLING_COLS = ["days_since_prev_visit"]
RAIN_COLS = ["rain_1d", "rain_3d", "rain_7d", "rain_30d", "rain_max_3d", "days_since_rain"]
CALENDAR_COLS = ["month", "doy_sin", "doy_cos", "dow"]
NUMERIC_STATIC_COLS = ["lat", "lon"]
CATEGORICAL_COLS = ["county", "water_body_class", "water_body_type", "regional_board"]

FEATURE_COLS = (HISTORY_COLS + SAMPLING_COLS + RAIN_COLS + CALENDAR_COLS
                + NUMERIC_STATIC_COLS + CATEGORICAL_COLS)
NUMERIC_COLS = [c for c in FEATURE_COLS if c not in CATEGORICAL_COLS]
TARGET = "exceed"


# --------------------------------------------------------------------------- history
def history_priors(sd: pd.DataFrame) -> tuple[float, float]:
    """Training-period exceedance rates (overall, and after rain) used for smoothing.
    `sd` must include a `rain_3d` column (see sample_rain)."""
    tr = sd[sd["sample_date"] <= config.TRAIN_END]
    wet = tr["rain_3d"] >= WET_SAMPLE_RAIN_3D_MM
    return float(tr["exceed"].mean()), float(tr.loc[wet, "exceed"].mean())


def sample_rain(sd: pd.DataFrame, cells: pd.DataFrame, rain_f: pd.DataFrame) -> pd.Series:
    """3-day prior rain for each past sample (station_day row)."""
    m = (sd[["station_id", "sample_date"]]
         .merge(cells[["station_id", "cell_id"]], on="station_id", how="left")
         .merge(rain_f[["cell_id", "date", "rain_3d"]], left_on=["cell_id", "sample_date"],
                right_on=["cell_id", "date"], how="left"))
    return pd.Series(m["rain_3d"].to_numpy(), index=sd.index)


def build_history(sd: pd.DataFrame, prior: float, prior_wet: float) -> pd.DataFrame:
    """One row per past sample with the station's state *including* that sample.

    Joining a query day to the latest row dated <= D - LAB_LAG_DAYS gives the
    station's history as known on day D. `sd` must include `rain_3d`.
    """
    h = sd.sort_values(["station_id", "sample_date"]).copy()
    g = h.groupby("station_id")

    out = pd.DataFrame({
        "station_id": h["station_id"],
        "hist_date": h["sample_date"],
        "last_exceed": h["exceed"].astype(float),
        "last_n_params": h["n_params"].astype(float),
    })
    for p in ["tc", "fc", "ec", "ent"]:
        out[f"last_{p}_log"] = np.log10(h[p].clip(lower=1))

    n = g.cumcount() + 1
    cum_exceed = g["exceed"].cumsum()
    out["hist_n_samples"] = n.astype(float)
    # smoothed toward the overall training rate so new stations aren't 0% or 100%
    k = config.PRIOR_STRENGTH
    out["hist_exceed_rate"] = (cum_exceed + prior * k) / (n + k)
    out["roll5_exceed_rate"] = g["exceed"].transform(
        lambda s: s.rolling(5, min_periods=1).mean())

    # exceedances in the 365 days up to and including this sample
    out["exceed_365d"] = (
        h.set_index("sample_date").groupby("station_id")["exceed"]
        .rolling("365D").sum().to_numpy()
    )
    out["last_exceed_date"] = h["sample_date"].where(h["exceed"] == 1)
    out["last_exceed_date"] = out.groupby("station_id")["last_exceed_date"].ffill()

    # Enterococcus level over the last 3 samples
    ent = out["last_ent_log"].groupby(h["station_id"])
    out["ent_mean3"] = ent.transform(lambda s: s.rolling(3, min_periods=1).mean())
    out["ent_max3"] = ent.transform(lambda s: s.rolling(3, min_periods=1).max())

    # how often THIS station failed after rain, smoothed toward the overall wet rate
    wet = (h["rain_3d"] >= WET_SAMPLE_RAIN_3D_MM).astype(int)
    cum_wet = wet.groupby(h["station_id"]).cumsum()
    cum_wet_ex = (wet * h["exceed"]).groupby(h["station_id"]).cumsum()
    out["wet_exceed_rate"] = (cum_wet_ex + prior_wet * k) / (cum_wet + k)
    out["n_wet_samples"] = cum_wet.astype(float)
    return out.reset_index(drop=True)


def attach_history(queries: pd.DataFrame, hist: pd.DataFrame) -> pd.DataFrame:
    """For each (station_id, sample_date) query, attach the latest history row
    whose result was known by then (hist_date <= sample_date - LAB_LAG_DAYS)."""
    q = queries[["station_id", "sample_date"]].copy()
    q["_key"] = q["sample_date"] - pd.Timedelta(days=config.LAB_LAG_DAYS)
    q["_order"] = np.arange(len(q))
    m = pd.merge_asof(
        q.sort_values("_key"), hist.sort_values("hist_date"),
        left_on="_key", right_on="hist_date", by="station_id", direction="backward",
    ).sort_values("_order")

    m["days_since_last_result"] = (m["sample_date"] - m["hist_date"]).dt.days
    m["days_since_last_exceed"] = (m["sample_date"] - m["last_exceed_date"]).dt.days
    return m.set_index(queries.index)[HISTORY_COLS]


def add_prev_visit(sd: pd.DataFrame) -> pd.Series:
    """Days since the station was last visited (any sample, result known or not)."""
    s = sd.sort_values(["station_id", "sample_date"])
    gap = s.groupby("station_id")["sample_date"].diff().dt.days
    return gap.reindex(sd.index)


# --------------------------------------------------------------------------- rain
def build_rain_features(rain: pd.DataFrame) -> pd.DataFrame:
    """Per cell and day D: rain features from days D-1 and earlier."""
    r = rain.sort_values(["cell_id", "date"]).copy()
    g = r.groupby("cell_id")["precip_mm"]
    prev = g.shift(1)  # rain on D-1
    pg = prev.groupby(r["cell_id"])
    r["rain_1d"] = prev
    for w in [3, 7, 30]:
        r[f"rain_{w}d"] = pg.transform(lambda s, w=w: s.rolling(w, min_periods=w).sum())
    r["rain_max_3d"] = pg.transform(lambda s: s.rolling(3, min_periods=3).max())

    wet_date = r["date"].where(r["precip_mm"] >= config.WET_DAY_MM)
    last_wet = wet_date.groupby(r["cell_id"]).transform(lambda s: s.ffill().shift(1))
    r["days_since_rain"] = (r["date"] - last_wet).dt.days
    return r[["cell_id", "date"] + RAIN_COLS]


# --------------------------------------------------------------------------- calendar
def calendar_features(dates: pd.Series) -> pd.DataFrame:
    doy = dates.dt.dayofyear
    return pd.DataFrame({
        "month": dates.dt.month,
        "doy_sin": np.sin(2 * np.pi * doy / 365.25),
        "doy_cos": np.cos(2 * np.pi * doy / 365.25),
        "dow": dates.dt.dayofweek,
    }, index=dates.index)


def station_static(stations: pd.DataFrame, cells: pd.DataFrame) -> pd.DataFrame:
    """Static attributes per station + its rain cell. Missing coordinates are
    filled from the station's grid cell location."""
    s = stations[["station_id"] + NUMERIC_STATIC_COLS + CATEGORICAL_COLS].merge(
        cells[["station_id", "cell_id", "cell_lat", "cell_lon"]], on="station_id", how="left")
    s["lat"] = s["lat"].fillna(s["cell_lat"])
    s["lon"] = s["lon"].fillna(s["cell_lon"])
    for c in CATEGORICAL_COLS:
        s[c] = s[c].astype(str)
    return s.drop(columns=["cell_lat", "cell_lon"])


def assign_split(dates: pd.Series) -> pd.Series:
    return pd.Series(
        np.select([dates <= config.TRAIN_END, dates <= config.VALID_END],
                  ["train", "valid"], "test"),
        index=dates.index,
    )


# --------------------------------------------------------------------------- build
def build_features() -> pd.DataFrame:
    sd = pd.read_parquet(config.STATION_DAY_PARQUET)
    stations = pd.read_parquet(config.STATIONS_PARQUET)
    cells = pd.read_parquet(config.STATION_CELLS_PARQUET)
    rain = pd.read_parquet(config.RAINFALL_PARQUET)

    sd = sd.sort_values(["station_id", "sample_date"]).reset_index(drop=True)
    rain_f = build_rain_features(rain)
    sd["rain_3d"] = sample_rain(sd, cells, rain_f)
    prior, prior_wet = history_priors(sd)

    hist = build_history(sd, prior, prior_wet)
    feats = sd[["station_id", "beach_id", "sample_date", TARGET]].copy()
    feats["split"] = assign_split(feats["sample_date"])
    feats = feats.join(attach_history(sd, hist))
    feats["days_since_prev_visit"] = add_prev_visit(sd)
    feats = feats.join(calendar_features(feats["sample_date"]))

    feats = feats.merge(station_static(stations, cells), on="station_id", how="left")

    feats = feats.merge(rain_f, left_on=["cell_id", "sample_date"],
                        right_on=["cell_id", "date"], how="left").drop(columns=["date"])

    for c in CATEGORICAL_COLS:
        feats[c] = feats[c].astype(str).astype("category")
    feats = feats[["station_id", "beach_id", "cell_id", "sample_date", "split", TARGET]
                  + FEATURE_COLS]
    feats.to_parquet(config.FEATURES_PARQUET, index=False)
    summarize(feats)
    return feats


def summarize(f: pd.DataFrame) -> None:
    print(f"Saved {config.FEATURES_PARQUET}: {len(f):,} rows x {len(FEATURE_COLS)} features\n")

    s = f.groupby("split", sort=False).agg(
        rows=(TARGET, "size"), exceed_rate=(TARGET, "mean"),
        start=("sample_date", "min"), end=("sample_date", "max"))
    s["exceed_rate"] = (s["exceed_rate"] * 100).round(1)
    print("Splits (exceed_rate in %):")
    print(s.to_string(), "\n")

    miss = f[FEATURE_COLS].isna().mean().mul(100).round(1)
    print("Missing values (%), features with any:")
    print(miss[miss > 0].to_string(), "\n")

    tr = f[f["split"] == "train"]
    print("Train exceedance rate by last KNOWN result (lab lag applied):")
    print(tr.groupby("last_exceed", dropna=False)[TARGET].agg(["size", "mean"]).round(3).to_string())
    print("\nAbsolute correlation with target (train, numeric):")
    corr = tr[NUMERIC_COLS].corrwith(tr[TARGET]).abs().sort_values(ascending=False)
    print(corr.round(3).to_string())


if __name__ == "__main__":
    build_features()
